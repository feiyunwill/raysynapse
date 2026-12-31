// SPDX-License-Identifier: MIT
#include "../../passes/frame-imports.hpp"
#include <iostream>
#include <optional>
#include <string_view>

namespace {
using namespace engine::gpu;
namespace fx = passes::focus;
using T = fx::Texture;
using K = fx::Kernel;
using Groups = std::array<glm::uvec2, 7>;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template<class Action>
void reject(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid focus work accepted");
}

fx::Bindings example() {
    fx::Bindings b{{11, 3}, 5, {307, 209}};
    for (unsigned i = 0; i < fx::textureCount; ++i)
        b.images[i] = {100 + i, 1};
    b.constants = {200, 1};
    return b;
}

void recipe() {
    static_assert(fx::select(false, false) == FocusTechnique::none);
    static_assert(fx::select(false, true) == FocusTechnique::none);
    static_assert(fx::select(true, false) == FocusTechnique::compact);
    static_assert(fx::select(true, true) == FocusTechnique::layered);
    static_assert(fx::frameSlot == 0 && fx::firstRead == 1 && fx::firstWrite == 6 && fx::samplerSlot == 8);
    static_assert(fx::steps.size() == 8 && fx::maxReads == 6 && fx::maxWrites == 2);
    using enum T;
    auto check = [](unsigned i, K kernel, unsigned occurrence, std::string_view stem, std::string_view entry,
                    std::initializer_list<T> reads, std::initializer_list<T> writes) {
        const auto& step = fx::steps[i];
        require(step.index == i && step.kernel == kernel && step.occurrence == occurrence, "Pass identity");
        require(step.program().stem == stem && step.program().entry == entry, "Shader selection");
        require(std::ranges::equal(step.reads, reads) && std::ranges::equal(step.writes, writes), "Shader slots");
        require(step.usesFeedback() == (i == 0 || i == 7), "History routing");
    };
    check(0, K::half, 0, "focus-half", "focusHalf", {picture, feedback}, {level0, shares});
    check(1, K::level, 0, "focus-level", "focusLevel", {level0}, {level1});
    check(2, K::level, 1, "focus-level", "focusLevel", {level1}, {level2});
    check(3, K::level, 2, "focus-level", "focusLevel", {level2}, {level3});
    check(4, K::tiles, 0, "focus-tiles", "focusTiles", {level0}, {ranges});
    check(5, K::spread, 0, "focus-spread", "focusSpread", {ranges}, {reach});
    check(6, K::gather, 0, "focus-gather", "focusGather", {level0, level1, level2, level3, reach}, {behind, front});
    check(7, K::composite, 0, "focus-ps", "psFocus", {behind, front, reach, feedback, shares, level0}, {});
    for (unsigned i = 0; i < fx::textureCount; ++i)
        require(fx::integer(T(i)) == (T(i) == shares), "Only silhouettes use unsigned integers");
    auto sizes = detail::focusSizes(307, 209);
    fx::validate(sizes);
    sizes.levels[3].x++;
    reject([&] { fx::validate(sizes); });
}

void graphContract(const fx::Bindings& b) {
    auto batch = fx::declare(b);
    std::vector<graph::Live> live;
    for (const auto& r : batch.resources)
        live.push_back({r, 1});
    auto compile = [&] { return graph::compile(batch, {b.domain, 1, live}); };
    const auto plan = compile();
    require(plan.order.size() == 8, "Missing passes");
    for (unsigned i = 0; i < 8; ++i) {
        const auto& pass = batch.passes[i];
        const auto& step = fx::steps[i];
        require(plan.order[i] == i && pass.name.view == b.view && pass.name.occurrence == step.occurrence,
                "Pass order or view identity");
        require((pass.effect == graph::Effect::publish) == step.composite(), "Composite must publish");
        std::size_t slot = 0;
        auto use = [&](unsigned resource, graph::Access access) {
            const auto& u = pass.uses.at(slot++);
            require(u.version == graph::Version{resource, 1} && u.state.access == access, "Incorrect graph use");
        };
        if (b.constants.object && step.kernel != K::level)
            use(fx::textureCount, graph::Access::uniformRead);
        for (auto image : step.reads)
            use(unsigned(image), graph::Access::sample);
        for (auto image : step.writes)
            use(unsigned(image), graph::Access::storageWrite);
        require(slot + unsigned(step.composite()) == pass.uses.size(), "Unexpected binding");
    }
    auto& target = batch.passes.back().uses.back();
    const auto picture = unsigned(T::picture);
    require(target.version == graph::Version{picture, 2} && target.previous == 1 &&
            target.load == graph::Load::load && target.store == graph::Store::store, "Picture blend contract");
    constexpr graph::State colour{graph::Stage::attachment, graph::Access::color, graph::Layout::color};
    constexpr graph::State sampled{graph::Stage::fragment, graph::Access::sample, graph::Layout::sampled};
    const auto state = b.sampledPicture ? sampled : colour;
    const auto& input = batch.resources[picture].external.value();
    require(input.version == 1 && input.entry == state && input.initialized, "Incorrect imported picture");
    plan.requireReturn(target.version, rhi::ImageRange{}, state);
    plan.requireReturn({unsigned(T::feedback), 1}, rhi::ImageRange{}, sampled);
    reject([&] { plan.requireReturn({picture, 1}, rhi::ImageRange{}, state); });
    reject([&] { plan.requireReturn(target.version, rhi::ImageRange{}, b.sampledPicture ? colour : sampled); });
    reject([&] { plan.requireReturn(target.version, rhi::ImageRange{.firstMip = 1}, state); });
    reject([&] { plan.requireReturn(target.version, rhi::ImageRange{.layerCount = 2}, state); });
    reject([&] { plan.requireReturn(target.version, rhi::ImageRange{.aspects = rhi::Aspect::depth}, state); });
    require(std::ranges::any_of(plan.edges, [&](const auto& edge) {
        return edge.resource == picture && edge.before == 7 && edge.after == graph::none &&
               edge.source == colour && edge.destination == sampled && edge.hazard == graph::Hazard::layout;
    }) == b.sampledPicture, "Incorrect final layout transition");
    require(plan.objects[unsigned(T::level0)] == graph::Lifetime{1, 8}, "Level 0 must survive the blend");
    require(plan.objects[unsigned(T::ranges)] == graph::Lifetime{5, 6}, "Tile range lifetime");
    // All images except the consumed tile ranges are live during the gather.
    constexpr auto bytes = 8u * (2 * 307 * 209 + 4 * 154 * 105 + 77 * 53 + 39 * 27 + 20 * 14 + 10 * 7);
    require(plan.peakBytes == bytes + (b.constants.object ? 32u : 0u), "Unexpected peak logical bytes");

    target.previous = 3;
    reject(compile);
    target.previous = 1;
    ++live[picture].bound.object.generation;
    reject(compile);
    --live[picture].bound.object.generation;
    batch.passes.front().uses.pop_back(); // Silhouette mask is now uninitialized.
    reject(compile);
}

void trace(fx::Schedule& schedule, const fx::Bindings& b, Groups expected) {
    schedule.prepare(b);
    unsigned position = 0;
    schedule.record(b, [&](const fx::Step& step, glm::uvec2 groups) {
        require(step.index == position && groups == expected.at(position), "Dispatch order or group count");
        ++position;
    }, [&](const fx::Step& step) {
        require(step.index == 7 && position == 7, "Premature or repeated blend");
        ++position;
    });
    require(position == 8, "Short recording");
}

void recording() {
    fx::Schedule schedule;
    auto b = example();
    unsigned writes = 0;
    auto refused = [&](const fx::Bindings& current) {
        auto write = [&](const auto&...) { ++writes; };
        reject([&] { schedule.record(current, write, write); });
        require(writes == 0, "Encoder called before complete preflight");
    };
    refused(b);
    const Groups odd{{{20, 14}, {10, 7}, {5, 4}, {3, 2}, {2, 1}, {2, 1}, {20, 14}}};
    std::optional<rhi::Session> owner;
    b.domain = owner.emplace().domain();
    trace(schedule, b, odd);
    auto foreign = b;
    rhi::Session other;
    foreign.domain = other.domain();
    refused(foreign);
    foreign.domain = owner.emplace().domain();
    refused(foreign);
    auto invalid = [&](auto mutate) {
        auto bad = b;
        mutate(bad);
        reject([&] { schedule.prepare(bad); });
        refused(bad);
        schedule.check(b); // Failed preparation preserves the last good view.
    };
    invalid([](auto& v) { v.domain.device = 0; });
    invalid([](auto& v) { v.domain.epoch = 0; });
    invalid([](auto& v) { v.size.x = 0; });
    invalid([](auto& v) { v.size = {INT32_MAX, INT32_MAX}; });
    invalid([](auto& v) { v[T::front].object = 0; });
    invalid([](auto& v) { v[T::front].generation = 0; });
    invalid([](auto& v) { v[T::picture] = v[T::front]; });
    invalid([](auto& v) { v[T::front].allocation = v[T::behind].allocation = 999; });
    invalid([](auto& v) { v.constants.allocation = v[T::level0].allocation = 99; });
    invalid([](auto& v) { v.constants.object = 0; });

    auto changed = [&](auto mutate) {
        auto stale = b;
        mutate(stale);
        refused(stale);
    };
    changed([](auto& v) { ++v.domain.epoch; });
    changed([](auto& v) { ++v.view; });
    changed([](auto& v) { v.sampledPicture = !v.sampledPicture; });
    changed([](auto& v) { ++v.constants.generation; });
    changed([](auto& v) { ++v[T::shares].generation; });
    changed([](auto& v) { v[T::feedback].object += 1ull << 32; });
    changed([](auto& v) { v[T::reach].allocation = 999; });
    changed([](auto& v) { ++v.size.x; });

    // A view ID can equal a buffer ID or an unrelated allocation token.
    auto distinct = b;
    distinct.constants.object = b[T::level0].object;
    distinct[T::front].allocation = b[T::behind].object;
    trace(schedule, distinct, odd);
    auto next = b;
    next[T::feedback].object += 1ull << 32;
    ++next.constants.generation;
    trace(schedule, next, odd);
    refused(b);
    trace(schedule, b, odd);
    b.size = {1920, 1080};
    trace(schedule, b, {{{120, 68}, {60, 34}, {30, 17}, {15, 9}, {8, 5}, {8, 5}, {120, 68}}});
    b.constants = {};
    b.size = {1, 1};
    Groups tiny;
    tiny.fill({1, 1});
    trace(schedule, b, tiny);
    ++b.domain.epoch;
    trace(schedule, b, tiny);
}

// The production bridge consumes descriptor snapshots taken at set creation.
// Exercise both uniform-buffer bindings and inline constants.
void adopted(fx::Bindings b) {
    fx::Schedule schedule;
    schedule.prepare(b);
    fx::Programs native{.domain = b.domain, .sampler = 39, .maximum = {20, 14, 1}};
    std::array<fx::Table, fx::steps.size()> bound{};
    fx::Tables tables;
    for (const auto& step : fx::steps) {
        const auto id = unsigned(step.kernel);
        native.kernels[id] = {600 + id, 700 + id};
        auto& table = bound[step.index];
        table = {800 + step.index, 700 + id, 1};
        table.slots[fx::samplerSlot] = {native.sampler, 1};
        table.slots[fx::frameSlot] = b.constants;
        for (unsigned slot = fx::firstRead; auto image : step.reads)
            table.slots[slot++] = b[image];
        for (unsigned slot = fx::firstWrite; auto image : step.writes)
            table.slots[slot++] = b[image];
        tables[step.index] = &table;
    }
    fx::Lease flight;
    unsigned encoded = 0;
    auto previous = b.external();
    const auto record = [&] {
        fx::Recording job(schedule, b, native, tables, previous, flight);
        require(flight.state() == rhi::QueueState::recorded && flight.size() == (b.constants.object ? 33 : 32),
                "Incomplete focus lease");
        const auto dispatch = [&](const rhi::Dispatch& command) {
            const auto& step = fx::steps.at(encoded++);
            const auto count = fx::groups(step, detail::focusSizes(b.size.x, b.size.y));
            require(command.pipeline.object == 600 + unsigned(step.kernel) &&
                        command.table.object == 800 + step.index &&
                        command.groups == rhi::Groups{count.x, count.y, 1}, "Focus dispatch lowering");
            unsigned written = 0;
            for (const auto& binding : command.bindings) {
                if (binding.access != rhi::BindingAccess::store)
                    continue;
                const auto& output = std::get<rhi::ImageBinding>(binding.resource);
                require(output.view.object == b[step.writes[written++]].object, "Stale focus storage image");
            }
            require(written == step.writes.size(), "Missing focus barrier input");
        };
        job.encode(dispatch, [&](const fx::Composite& command) {
            require(encoded++ == 7 && command.pipeline.object == 605 && command.table.table.object == 807,
                    "Composite must follow all seven dispatches");
        });
    };
    const auto refuse = [&] {
        reject(record);
        require(encoded == 0 && flight.state() == rhi::QueueState::idle, "Partial focus recording");
    };
    ++previous.picture;
    refuse();
    previous = b.external();
    ++previous.feedback;
    refuse();
    previous = b.external();
    auto& feedback = bound.back().slots[fx::firstRead + 3];
    ++feedback.allocation;
    refuse();
    --feedback.allocation;
    ++feedback.generation;
    refuse();
    --feedback.generation;
    ++bound[6].layout;
    refuse();
    --bound[6].layout;
    native.maximum.y = 13;
    refuse();
    native.maximum.y = 14;
    native.kernels.back().pipeline = 0;
    refuse();
    native.kernels.back().pipeline = 605;
    record();
    require(encoded == 8, "Short adopted focus chain");
    flight.submitting();
    require(flight.submitted({b.domain, 18}) && !flight.complete({b.domain, 17}) &&
                flight.complete({b.domain, 18}), "View recycled before its final consumer");
}

// Frame imports follow actual queue acceptance. A failed presentation can
// follow a successful submission and must not cancel the slot's ownership.
void retirement() {
    using enum rhi::QueueState;
    const auto prepare = [](auto& lease, rhi::Domain domain) {
        lease.begin(domain);
        lease.retain(rhi::Import<rhi::Buffer>{{{domain, 0, 1}}, 42});
        lease.seal();
    };
    passes::FrameImports batch;
    prepare(batch.lens, {3, 5});
    batch.field.begin({4, 9});
    try {
        batch.submitting();
        throw std::runtime_error("Unsealed field joined final submission");
    } catch (const std::logic_error&) {}
    require(batch.lens.state() == recorded && batch.field.abandon() && batch.lens.abandon(),
            "Invalid field pinned lens imports");
    prepare(batch.field, {4, 9});
    batch.submitting();
    batch.submitted(8);
    batch.finished(8, true);
    prepare(batch.lens, {3, 5});
    prepare(batch.field, {4, 9});
    batch.submitting();
    batch.submitted(8);
    batch.finished(8, true);
    require(batch.lens.state() == uncertain && batch.field.state() == uncertain &&
                batch.lens.size() && batch.field.size(),
            "Partial replay released imports from the same command list");
    batch.lens.queueDestroyed({3, 5});
    batch.field.queueDestroyed({4, 9});
    passes::FrameImports slot;
    const auto record = [&](bool lens, bool field) {
        if (lens) prepare(slot.lens, {3, 5});
        if (field) prepare(slot.field, {4, 9});
    };
    {
        passes::FrameImports::Recording attempt{slot};
        record(true, true);
    }
    require(slot.field.state() == idle && slot.lens.state() == idle, "Abandoned prepare retained imports");
    record(true, true);
    slot.submitting();
    slot.rejected();
    require(!slot.field.size() && !slot.lens.size(), "Rejected submit left imports pinned");
    for (unsigned flags = 1; flags <= 3; ++flags) {
        const auto serial = flags + 10u;
        {
            passes::FrameImports::Recording attempt{slot};
            record(flags & 1, flags & 2);
            slot.submitting();
            slot.submitted(serial);
            slot.rejected(); // A presentation error cannot reject the accepted list.
        }
        try {
            slot.retire([&](auto ticket) { return ticket < serial; });
            throw std::runtime_error("Released imports before the fence");
        } catch (const std::logic_error&) {}
        require(slot.lens.size() == (flags & 1) && slot.field.size() == (flags >> 1),
                "A failed present cancelled accepted imports");
        slot.retire([&](auto ticket) { return ticket == serial; });
    }
    record(true, true);
    slot.submitting();
    slot.submitted(21);
    slot.finished(21, true);
    require(!slot.field.size() && !slot.lens.size(), "Browser callback failed to retire resources");
    record(true, false);
    slot.submitting();
    slot.submitted(22);
    slot.finished(22, false);
    slot.rejected();
    require(slot.lens.state() == uncertain && slot.lens.size() == 1, "Late error recycled resources");
    {
        passes::FrameImports::Recording attempt{slot};
        record(false, true);
        slot.field.submitting();
        slot.field.quarantine();
        slot.rejected();
    }
    require(slot.field.state() == uncertain && slot.field.size() == 1, "Missing signal recycled resources");
}
} // namespace

int main() try {
    retirement();
    recipe();
    auto b = example();
    graphContract(b);
    adopted(b);
    b.sampledPicture = true;
    for (unsigned i = 0; i < fx::textureCount; ++i)
        b.images[i].allocation = 5000 + i;
    graphContract(b);
    adopted(b);
    b = example();
    b.constants = {};
    graphContract(b);
    adopted(b);
    recording();
    std::cout << "Focus recipe, graph and recording checks passed\n";
} catch (const std::exception& e) {
    std::cerr << "Focus test failed: " << e.what() << '\n';
    return 1;
}
