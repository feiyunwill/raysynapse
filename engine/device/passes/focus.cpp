// SPDX-License-Identifier: MIT
#include "focus-graph.hpp"

namespace engine::gpu::passes::focus {
namespace {
using graph::Access;
using graph::Layout;
using graph::Stage;
using graph::State;

constexpr State color{Stage::attachment, Access::color, Layout::color};
constexpr State storage{Stage::compute, Access::storageWrite, Layout::general};
constexpr State sampled(Stage stage) { return {stage, Access::sample, Layout::sampled}; }
constexpr State boundary(const Bindings& b) { return b.sampledPicture ? sampled(Stage::fragment) : color; }
constexpr State uniform(Stage stage) { return {stage, Access::uniformRead, Layout::general}; }

// Object handles and backing allocations belong to different namespaces.
// In particular an image view and a uniform buffer can share a numeric ID.
bool overlaps(Binding a, Binding b) {
    return a.allocation && a.allocation == b.allocation;
}

// Each image is a dedicated single-level view. Validate the full owner tokens
// before using their indices as compact slots local to this batch.
void validateBindings(const Bindings& b) {
    if (!b.domain.device || !b.domain.epoch)
        throw std::invalid_argument("Focus requires a live device");
    if (!b.size.x || !b.size.y || b.size.x > INT32_MAX || b.size.y > INT32_MAX ||
        std::uint64_t(b.size.x) * b.size.y > UINT64_MAX / (8 * textureCount))
        throw std::invalid_argument("Invalid focus view extent");
    if (b.constants != Binding{} && (!b.constants.object || !b.constants.generation))
        throw std::invalid_argument("Missing focus frame buffer or generation");
    for (unsigned i = 0; i < textureCount; ++i) {
        const auto image = b.images[i];
        if (!image.object || !image.generation)
            throw std::invalid_argument("Missing focus image or generation");
        for (unsigned j = 0; j < i; ++j)
            if (image.object == b.images[j].object || overlaps(image, b.images[j]))
                throw std::invalid_argument("Focus images must have distinct storage");
        if (overlaps(image, b.constants))
            throw std::invalid_argument("Focus frame buffer overlaps an image");
    }
}

graph::Resource image(const Bindings& b, const detail::FocusSizes& sizes, Texture texture) {
    const auto size = extent(texture, sizes, b.size);
    const auto bytes = std::uint64_t(size.x) * size.y * 8;
    const rhi::Identity id{b.domain, unsigned(texture), b[texture].generation};
    const auto shape = graph::Shape{{size.x, size.y}, 1, 1, 1, integer(texture) ? 2u : 1u, rhi::Aspect::color};
    graph::Resource resource{graph::Kind::image, id, id, {0, bytes}, bytes, graph::allow(Access::sample), shape, {}};
    if (texture == Texture::picture) {
        resource.usages |= graph::allow(Access::color);
        resource.external = graph::Boundary{1, true, boundary(b), boundary(b), {}};
    } else if (texture == Texture::feedback) {
        const auto state = sampled(Stage::fragment);
        resource.external = graph::Boundary{1, true, state, state, {}};
    } else {
        resource.usages |= graph::allow(Access::storageWrite);
    }
    return resource;
}

graph::Pass pass(const Bindings& b, const detail::FocusSizes& sizes, const Step& step) {
    const auto stage = step.composite() ? Stage::fragment : Stage::compute;
    const auto size = step.composite() ? b.size : extent(step.writes.front(), sizes, b.size);
    const auto program = 0x464f4300u + unsigned(step.kernel); // FOC and the kernel ordinal.
    graph::Pass p{{program, b.view, step.occurrence}, program, program, {size.x, size.y}, {}, {}};
    // Keep the existing submission order, including independent branches.
    if (step.index)
        p.after.push_back(step.index - 1);
    // The reduction uses image dimensions only. Inline constants and the
    // immutable clamp sampler do not introduce a separate memory dependency.
    if (b.constants.object && step.kernel != Kernel::level)
        p.uses.push_back({{textureCount, 1}, rhi::ByteRange{0, sizeof(detail::FocusFrame)}, uniform(stage)});
    for (auto texture : step.reads)
        p.uses.push_back({{unsigned(texture), 1}, rhi::ImageRange{}, sampled(stage)});
    for (auto texture : step.writes)
        p.uses.push_back({{unsigned(texture), 1}, rhi::ImageRange{}, storage});
    if (step.composite()) {
        p.uses.push_back({{unsigned(Texture::picture), 2}, rhi::ImageRange{}, color, 1, graph::Load::load, graph::Store::store});
        p.effect = graph::Effect::publish;
    }
    return p;
}
} // namespace

graph::Batch declare(const Bindings& b) {
    validateBindings(b);
    const auto sizes = detail::focusSizes(b.size.x, b.size.y);
    graph::Batch batch;
    batch.resources.reserve(textureCount + 1);
    for (unsigned i = 0; i < textureCount; ++i)
        batch.resources.push_back(image(b, sizes, Texture(i)));
    if (b.constants.object) {
        const rhi::Identity id{b.domain, textureCount, b.constants.generation};
        const auto state = uniform(Stage::compute);
        constexpr auto bytes = sizeof(detail::FocusFrame);
        batch.resources.push_back({graph::Kind::buffer, id, id, {0, bytes}, bytes, graph::allow(Access::uniformRead),
                                   {}, graph::Boundary{1, true, state, state, {}}});
    }
    batch.passes.reserve(steps.size());
    for (const auto& step : steps)
        batch.passes.push_back(pass(b, sizes, step));
    return batch;
}

void Schedule::prepare(const Bindings& b) {
    if (prepared.domain != b.domain || !prepared.domain.device || prepared.sampledPicture != b.sampledPicture ||
        bool(prepared.constants.object) != bool(b.constants.object)) {
        const auto batch = declare(b);
        // This is a one-recording lease. The native owner is responsible for
        // retaining the actual objects beyond recording until GPU completion.
        std::array<graph::Live, textureCount + 1> live{};
        for (unsigned i = 0; i < batch.resources.size(); ++i)
            live[i] = {batch.resources[i], 1};
        const auto plan = graph::compile(batch, {b.domain, 1, std::span(live).first(batch.resources.size())});
        if (plan.order.size() != steps.size())
            throw std::logic_error("Incomplete focus schedule");
        plan.requireReturn({unsigned(Texture::picture), 2}, rhi::ImageRange{}, boundary(b));
        plan.requireReturn({unsigned(Texture::feedback), 1}, rhi::ImageRange{}, sampled(Stage::fragment));
        if (b.constants.object)
            plan.requireReturn({textureCount, 1}, rhi::ByteRange{0, sizeof(detail::FocusFrame)}, uniform(Stage::compute));
        std::ranges::copy(plan.order, order.begin());
    } else {
        // Shape, format, usages, one level per texture and disjoint storage
        // are fixed by construction. No prior extents or object references are
        // taken from the graph when a view changes size or rotates histories.
        validateBindings(b);
    }
    sizes = detail::focusSizes(b.size.x, b.size.y);
    prepared = b;
}

void Schedule::check(const Bindings& b) const {
    if (!prepared.domain.device || b != prepared)
        throw std::invalid_argument("Focus bindings changed after preparation");
}

namespace {
template<class Ref>
rhi::Import<Ref> adopt(rhi::Domain domain, unsigned slot, Binding b) {
    return {Ref{{domain, slot, b.generation}}, b.object, b.allocation};
}
} // namespace

Recording::Recording(const Schedule& schedule, const Bindings& current, const Programs& native,
                     const Tables& tables, Images previous, Lease& flight)
    : lease(flight), compute(native.domain, commands, native.maximum) {
    if (!previous.picture || !previous.feedback || previous.picture == previous.feedback || previous != current.external())
        throw std::invalid_argument("Focus images do not match the resolve");
    if (native.domain != current.domain)
        throw std::invalid_argument("Focus program belongs to another device");
    const auto domain = native.domain;
    const auto linear = Binding{native.sampler, 1}; // Immutable for this device incarnation.
    const auto inlineBytes = current.constants.object ? 0u : unsigned(sizeof(detail::FocusFrame));
    const auto prepare = [&](const Step& step, glm::uvec2 count = {}) {
        using enum rhi::BindingAccess;
        const auto id = unsigned(step.kernel);
        const auto program = native.kernels[id];
        const auto* set = tables[step.index];
        if (!set)
            throw std::invalid_argument("Missing focus descriptors");
        const auto actual = [&](unsigned slot, Binding expected) {
            if (set->slots[slot] != expected)
                throw std::invalid_argument("Stale focus descriptor");
            return set->slots[slot];
        };
        auto& resources = bindings[step.index];
        std::array<rhi::BindingSlot, samplerSlot + 1> schema;
        unsigned n = 0;
        if (!inlineBytes) {
            schema[n] = {frameSlot, uniform};
            const auto buffer = adopt<rhi::Buffer>(domain, textureCount, actual(frameSlot, current.constants));
            constexpr auto bytes = sizeof(detail::FocusFrame);
            resources[n++] = {frameSlot, uniform, rhi::BufferBinding{buffer, {0, bytes}, bytes}};
        }
        const auto image = [&](unsigned slot, Texture texture, rhi::BindingAccess access) {
            const auto format = integer(texture) ? 2u : 1u;
            schema[n] = {slot, access, format};
            const auto view = adopt<rhi::View>(domain, unsigned(texture), actual(slot, current[texture]));
            resources[n++] = {slot, access, rhi::ImageBinding{view, {}, format}};
        };
        for (unsigned slot = firstRead; auto texture : step.reads)
            image(slot++, texture, sample);
        for (unsigned slot = firstWrite; auto texture : step.writes)
            image(slot++, texture, store);
        schema[n] = {samplerSlot, rhi::BindingAccess::sampler};
        resources[n++] = {samplerSlot, rhi::BindingAccess::sampler,
                          adopt<rhi::Sampler>(domain, 0, actual(samplerSlot, linear))};
        const rhi::LayoutDesc layout{adopt<rhi::BindingLayout>(domain, id, {program.layout, 1}),
                                     std::span(schema).first(n), inlineBytes};
        const rhi::DescriptorTable table{
            adopt<rhi::BindingSet>(domain, step.index, {set->object, set->generation}),
            adopt<rhi::BindingLayout>(domain, id, {set->layout, 1}), std::span(resources).first(n)};
        if (step.composite()) {
            final = {adopt<rhi::Graphics>(domain, id, {program.pipeline, 1}), table};
            rhi::validateBindings(domain, layout, table, inlineBytes);
            lease.retain(final.pipeline);
            rhi::visitBindings(table, [&](const auto& resource) { lease.retain(resource); });
        } else {
            const auto pipeline = adopt<rhi::Compute>(domain, id, {program.pipeline, 1});
            compute.dispatch(lease, {pipeline, layout, step.program().stem}, table, {count.x, count.y}, inlineBytes);
        }
    };
    lease.begin(domain);
    try {
        schedule.record(current, prepare, prepare);
        lease.seal();
    } catch (...) {
        (void)lease.abandon();
        throw;
    }
}

} // namespace engine::gpu::passes::focus
