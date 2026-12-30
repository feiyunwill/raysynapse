// SPDX-License-Identifier: MIT
#include "fixtures.hpp"
#include <array>

namespace tests {
// Fixed odd-size oracle based on focus.hpp and the three Focus encoders.
// No feature selection or backend policy. Bytes are logical, unpadded RGBA16F
// fixture allocations, not measured production heap residency.
namespace {
enum Texture : Index { scene, feedback, target, level0, level1, level2, level3, shares, ranges, reach, behind, front };
enum Kernel : Index { half = 1, reduce, tiles, spread, gather, composite };
constexpr Extent full{307, 209}, layer{154, 105}, grid{10, 7};
constexpr Extent sizes[] = {full, full, full, layer, {77, 53}, {39, 27}, {20, 14}, layer, grid, grid, layer, layer};

Batch focus() {
    Batch b;
    for (auto size : sizes)
        b.resources.push_back(image(Index(b.resources.size()), size));
    b.resources[scene].external = Boundary{4, true, color, color};
    b.resources[feedback].external = Boundary{4, true, fragment, fragment};
    b.resources[target].external = Boundary{2, false, color, fragment};
    const auto dispatch = [&](Kernel kernel, Index occurrence, std::initializer_list<Index> inputs,
                              std::initializer_list<Index> outputs) {
        auto p = pass(kernel, {});
        p.name.occurrence = occurrence;
        p.extent = sizes[*outputs.begin()];
        for (auto r : inputs)
            p.uses.push_back(access(r, r <= feedback ? 4u : 1u, sampled, ImageRange{}));
        for (auto r : outputs)
            p.uses.push_back(access(r, 1, write, ImageRange{}));
        b.passes.push_back(std::move(p));
    };
    dispatch(half, 0, {scene, feedback}, {level0, shares});
    dispatch(reduce, 0, {level0}, {level1});
    dispatch(reduce, 1, {level1}, {level2});
    dispatch(reduce, 2, {level2}, {level3});
    dispatch(tiles, 0, {level0}, {ranges});
    dispatch(spread, 0, {ranges}, {reach});
    dispatch(gather, 0, {level0, level1, level2, level3, reach}, {behind, front});
    auto draw = pass(composite, {});
    draw.extent = full;
    for (auto r : {behind, front, reach, feedback, shares, level0})
        draw.uses.push_back(access(r, r == feedback ? 4u : 1u, fragment, ImageRange{}));
    draw.uses.push_back(attachment(target, 3));
    draw.effect = Effect::publish;
    b.passes.push_back(std::move(draw));
    return b;
}

struct FocusSpy {
    std::vector<Extent> groups;
    std::vector<Index> reads;
    unsigned triangles = 0;
    void begin(const Batch&, const Plan&) {}
    void encode(Index, const Pass& p) {
        if (p.program == composite) {
            ++triangles;
            for (const auto& use : p.uses)
                if (use.state == fragment)
                    reads.push_back(use.version.resource);
        } else
            groups.push_back({(p.extent.width + 7) / 8, (p.extent.height + 7) / 8});
    }
    void end() {}
};
} // namespace
void focusTests(Suite& t) {
    auto b = focus();
    const auto now = snapshot(b);
    FocusSpy spy;
    const auto plan = record(b, {device, ticket, now}, spy);
    t.check(spy.groups == std::vector<Extent>{{20, 14}, {10, 7}, {5, 4}, {3, 2}, {2, 1}, {2, 1}, {20, 14}},
            "Focus dispatch dimensions");
    t.check(spy.triangles == 1 && spy.reads == std::vector<Index>{behind, front, reach, feedback, shares, level0},
            "Focus composite bindings");
    t.check(plan.order == std::vector<Index>{0, 1, 2, 3, 4, 5, 6, 7}, "Stable focus order");
    t.check(plan.objects[level0] == Lifetime{1, 8} && plan.objects[level3] == Lifetime{4, 7} &&
                plan.objects[shares] == Lifetime{1, 8} && plan.objects[ranges] == Lifetime{5, 6},
            "Focus resource lifespan");
    t.check(life(plan, {feedback, 4}) == Lifetime{0, 9} && life(plan, {target, 3}) == Lifetime{8, 9},
            "Imported and exported versions");
    t.check(plan.returned.size() == 3 && plan.returned.back().version == Version{target, 3} &&
                plan.returned.back().state == fragment,
            "Next external consumer");
    // All full-size allocations are retained throughout. At gather, the old tile ranges
    // have expired but reach, four levels, shares and both blur layers are live.
    constexpr Bytes peak = 8ull * (3 * 307 * 209 + 4 * 154 * 105 + 77 * 53 + 39 * 27 + 20 * 14 + 10 * 7);
    t.check(plan.peakBytes == peak, "Exact focus peak");
    t.check(edge(plan, Hazard::readAfterWrite, 6, 7) && edge(plan, Hazard::layout, 6, 7), "Gather to composite");
    b.explicitOrder = true;
    for (Index n = 1; n < b.passes.size(); ++n)
        b.passes[n].after.push_back(n - 1);
    const auto baseline = t.run(b);
    t.check(baseline.order == plan.order && baseline.objects == plan.objects && baseline.peakBytes == peak,
            "Explicit focus oracle");
    b.passes[7].uses[0].version.number = 8;
    t.reject(b, "Missing producer");
    b = focus();
    b.passes[2].name.occurrence = 0;
    t.reject(b, "Duplicate pass");
    b = focus();
    b.resources[target].shape.extent.width -= 1;
    t.reject(b, "extent mismatch");
    b = focus();
    auto resized = now;
    resized[feedback].bound.object.generation++;
    t.reject(b, "changed binding", {device, ticket, resized});
    b.resources[feedback] = resized[feedback].bound;
    t.check(t.run(b).objects == plan.objects, "Rebound focus history");
}
} // namespace tests
