// SPDX-License-Identifier: MIT
#include "../../passes/focus-graph.hpp"
#include <iostream>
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
    require(std::ranges::any_of(plan.returned, [&](const auto& r) {
        return r.version == target.version && r.initialized && r.state.access == graph::Access::color;
    }), "Missing published picture");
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
    trace(schedule, b, odd);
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
} // namespace

int main() try {
    recipe();
    auto b = example();
    graphContract(b);
    b.constants = {};
    graphContract(b);
    recording();
    std::cout << "Focus recipe, graph and recording checks passed\n";
} catch (const std::exception& e) {
    std::cerr << "Focus test failed: " << e.what() << '\n';
    return 1;
}
