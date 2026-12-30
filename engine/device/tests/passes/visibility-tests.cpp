// SPDX-License-Identifier: MIT
#include "../../passes/visibility.hpp"
#include "../../passes/cluster-walk.hpp"
#include <iostream>

namespace {
using namespace engine::gpu;
namespace vis = passes::visibility;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template<class Error = std::invalid_argument, class Test>
void reject(std::string_view reason, Test test) {
    try {
        test();
    } catch (const Error& issue) {
        if (issue.what() == reason)
            return;
        throw;
    }
    throw std::runtime_error("Expected a refused visibility pass");
}

void levels() {
    for (const auto pixels : {glm::uvec2{1, 1}, glm::uvec2{17, 7}, glm::uvec2{1919, 1080}, glm::uvec2{65536, 1}}) {
        const pyramid::Pyramid shape(pixels);
        for (const auto samples : {1u, 4u}) {
            unsigned next = 0;
            auto size = pixels;
            std::uint64_t cursor = 0;
            const auto check = [&](vis::Depth::Level level) {
                size = (size + 1u) / 2u;
                require(level.index == next++ && level.x == (size.x + 7) / 8 && level.y == (size.y + 7) / 8 &&
                            level.output == rhi::ByteRange{cursor, 4ull * size.x * size.y},
                        "Mip dispatch and byte range");
                cursor += level.output.size;
            };
            vis::Depth(samples).record(shape, 4ull * shape.texels, [&](auto first, bool four) {
                require(!next && four == (samples == 4), "First kernel sample count");
                check(first);
            }, [&](auto reduction) {
                require(next != 0, "Reduction before input");
                check(reduction);
            });
            require(next == shape.levels && cursor == 4ull * shape.texels, "Incomplete reduction");
        }
    }

    unsigned issued = 0;
    pyramid::Pyramid shape({27, 21});
    auto tryDepth = [&](unsigned samples = 1) {
        vis::Depth(samples).record(shape, 4ull * shape.texels, [&](auto, bool) { ++issued; }, [&](auto) { ++issued; });
    };
    reject("Unsupported depth pyramid sample count", [&] { tryDepth(2); });
    --shape.texels;
    reject("Incomplete depth pyramid storage", [&] { tryDepth(); });
    ++shape.texels;
    ++shape.mips[shape.levels - 1].x;
    reject("Invalid depth pyramid layout", [&] { tryDepth(); });
    shape.levels = 0;
    reject("Invalid depth pyramid level count", [&] { tryDepth(); });
    require(!issued, "Invalid final mip must not issue an earlier dispatch");
}

void rounds() {
    auto trace = [](vis::Recovery plan, bool missing) {
        std::string order;
        plan.record(missing, [&] { order += 'D'; }, [&] { order += 'P'; }, [&] { order += 'C'; },
                    [&] { order += 'H'; }, [&](bool repeat) { order += repeat ? "2" : "-"; });
        return order;
    };
    require(trace({false, false}, true).empty(), "Empty view");
    require(trace({true, false}, false) == "DPC2", "Recover clusters only");
    require(trace({false, true}, false) == "DPH-", "All tested objects were predicted");
    require(trace({false, true}, true) == "DPH2", "Moving occluder");
    require(trace({true, true}, false) == "DPCH2", "Shared pyramid");
    require(trace({true, true, false, false}, true) == "DCH-", "Independent kernels, no depth load");
    require(trace({false, true, false, true}, true) == "DH2", "Load earlier depth");
    using enum clusters::Current::Rounds;
    const vis::Recovery view{false, true};
    require(view.picked(both) == first && view.picked(second) == none, "No repeated ordinary clusters");
    require(view.hiddenRound(clusters::Lists::CAMERA, first) == hidden::FIRST &&
                view.hiddenRound(clusters::Lists::CAMERA, second) == hidden::SECOND &&
                view.hiddenRound(clusters::Lists::CAMERA, both) == hidden::BOTH &&
                view.hiddenRound(clusters::Lists::page(0, true), first) == hidden::NONE &&
                view.hiddenRound(clusters::Lists::CAMERA, none) == hidden::NONE,
            "Shadow and unfiltered views draw all objects");
    struct Change { glm::mat4 matrix; };
    const std::array pages{Change{glm::mat4(2)}, Change{glm::mat4(3)}};
    std::array<clusters::View, clusters::VIEWS> rows;
    auto mirrored = glm::mat4(1);
    mirrored[0][0] = -1;
    vis::views(rows, mirrored, {19, 9}, std::span<const Change>{}, []() -> unsigned {
        throw std::runtime_error("Read absent shadow table");
    });
    require(rows[0].vp == mirrored && rows[0].depths.z == 9.5f, "Mirrored LOD projection");
    vis::views(rows, mirrored, {19, 9}, pages, [] { return 64; });
    for (std::size_t p = 0; p < pages.size(); ++p)
        for (const bool moving : {false, true}) {
            const auto& row = rows[clusters::Lists::page(p, moving)];
            require(row.vp == pages[p].matrix && row.depths.z == (p ? 96.f : 64.f), "Caster LOD projection");
        }
}

struct Scene {
    hidden::Plan plan;
    std::vector<unsigned> bits;
    vis::Bindings bound{};
    explicit Scene(unsigned objects = 65) {
        plan.begin(objects);
        for (unsigned id = 0; id < objects; ++id)
            plan.add(id, {glm::vec3(0), glm::vec3(1)}, 1000);
        bound = {{1, 4ull * (hidden::PARTS * plan.words() + hidden::COUNTS)}, {2, 16ull * plan.words()},
                 {3, 4ull * plan.places()}, {4, 20ull * plan.calls()}};
    }
    void begin(vis::Writer& owner, vis::Occlusion& work, std::span<const unsigned> shown = {}) {
        const auto info = work.prepare(owner, bound, plan, shown, bits, glm::mat4(1), {17, 9, 1, 0},
                                       pyramid::Pyramid({17, 9}).mips);
        require(info.sizes.x == plan.boxes.size() && info.sizes.y == plan.words() && info.screen.z == 1,
                "Hidden uniform counts and reversed depth");
    }
};

void clusterWalk() {
    using namespace clusters;
    namespace selection = engine::gpu::passes::selection;
    using Walk = selection::Walk<char>;
    const auto capacity = 4ull * Room::arguments();
    std::string calls;
    const auto execute = [&](unsigned turn, unsigned steps, unsigned tries, bool second, std::uint64_t bytes) {
        Walk::record(turn, steps, tries, second, bytes,
                     {'N', 'T', 'L', 'S', 'R', 'P', 'G', 'B', 'I', 'D'},
                     [&](char kernel) { calls += kernel; },
                     [&](char kernel, Argument at) {
            require((kernel == 'L' && at == LATER_ARGS) || (kernel == 'R' && at == RECORD_ARGS) ||
                        (kernel == 'G' && at == GROUP_ARGS) || (kernel == 'I' && at == INDEX_ARGS),
                    "Unexpected indirect argument range");
            calls += kernel;
        });
    };
    execute(PICTURE, 0, 0, false, capacity);
    require(calls == "PGBID", "Empty turn still emits counters and draw commands");
    calls.clear();
    execute(SHADOWS, 2, 1, false, capacity);
    require(calls == "SRSRPGTSRSRPGBID", "Retry starts at the root");
    calls.clear();
    execute(PICTURE, 2, 1, true, capacity);
    require(calls == "NLRSRPGTLRSRPGBID", "Second round starts with previously held records");
    calls.clear();
    reject("Invalid cluster walk", [&] { execute(SHADOWS, 2, 0, true, capacity); });
    reject("Invalid cluster walk", [&] { execute(PICTURE, 2, RETRIES + 2, false, capacity); });
    reject("Invalid cluster walk", [&] { execute(PICTURE, engine::render::clusters::MOST_STEPS + 1, 0, false, capacity); });
    reject("Cluster arguments exceed their buffer", [&] { execute(PICTURE, 1, 0, false, capacity - 1); });
    require(calls.empty(), "Failed walk reached the encoder");

    unsigned looks = 0;
    const auto rest = [&] { ++looks; return false; };
    require(!Walk::again(SHADOWS, 1, true, true, rest) && !Walk::again(PICTURE, 1, false, true, rest) &&
                Walk::again(PICTURE, 1, true, true, rest) && !Walk::again(PICTURE, 0, true, false, rest) && !looks,
            "Unneeded occlusion look altered the cadence");
    require(!Walk::again(PICTURE, 0, true, true, rest) && looks == 1, "Resting camera");
    require(Walk::again(PICTURE, 0, true, true, [] { return true; }), "Recover an occluded cluster");

    using enum Current::Rounds;
    std::vector<std::uint64_t> draws;
    const auto emit = [&](auto offset) { draws.push_back(offset); };
    selection::draw(0, 0, none, emit);
    selection::draw(5, 2, first, emit); // The shadow turn has more bins than the camera.
    selection::draw(1, 2, second, emit);
    selection::draw(0, 2, both, emit);
    require(draws == std::vector<std::uint64_t>{196, 156, 96, 136}, "Indirect draw prefix and stride");
    reject("Invalid cluster draw bin", [&] { selection::draw(2, 2, both, emit); });
    require(draws.size() == 4, "Partial draw before rejection");
}

void commands() {
    vis::Writer owner;
    for (const auto count : {1u, 65u, hidden::MOST}) {
        Scene scene(count);
        vis::Occlusion work;
        const std::array shown{1u};
        scene.begin(owner, work, shown);
        auto& plan = scene.plan;
        plan.enter(hidden::FIRST);
        require(plan.ask(0, count, 3, 9).way == (count == 1 ? hidden::Plan::Way::direct : hidden::Plan::Way::listed),
                "Predicted set");
        std::vector<unsigned> groups;
        work.record(scene.bound, [&](unsigned x) { groups.push_back(x); }, [&](unsigned x) { groups.push_back(x); },
                    [&] { groups.push_back(0); });
        require(groups == std::vector<unsigned>{(count + 63) / 64, (count / 32 + 64) / 64, 0},
                "Test, prefixes, indirect dispatch order");
        plan.enter(hidden::SECOND);
        const auto next = plan.ask(0, count, 3, 9);
        require(next.way == (count == 1 ? hidden::Plan::Way::nothing : hidden::Plan::Way::counted), "Recovery set");
        if (count == hidden::MOST) {
            plan.enter(hidden::BOTH);
            for (unsigned i = 1; i < hidden::COMMANDS; ++i)
                require(plan.ask(1, 1, 0, 3).way == hidden::Plan::Way::counted, "Command capacity");
            require(plan.ask(1, 1, 0, 3).way == hidden::Plan::Way::direct, "Full list falls back to direct");
        }
        const auto dispatch = work.close(scene.bound, plan);
        require(dispatch == std::array{count == 1 ? 0u : count == 65 ? 1u : hidden::COMMANDS, 1u, 1u},
                "Late argument count, including zero");
        reject<std::logic_error>("Stale or unordered occlusion recording", [&] { (void)work.close(scene.bound, plan); });
    }
}

void refusals() {
    vis::Writer owner;
    vis::Occlusion work;
    Scene empty(0), scene;
    reject("Invalid occlusion recording", [&] { empty.begin(owner, work); });
    --scene.bound.arguments.bytes;
    reject("Missing or short occlusion storage", [&] { scene.begin(owner, work); });
    ++scene.bound.arguments.bytes;
    scene.bound.arguments.object = scene.bound.objects.object;
    reject("Aliased occlusion storage", [&] { scene.begin(owner, work); });
    require(!owner.version && scene.bits.empty(), "Rejected before prediction");
    scene.bound.arguments.object = 4;
    scene.begin(owner, work);
    unsigned issued = 0;
    auto draw = [&](vis::Occlusion& job) {
        job.record(scene.bound, [&](unsigned) { ++issued; }, [&](unsigned) { ++issued; }, [&] { ++issued; });
    };
    constexpr auto stale = "Stale or unordered occlusion recording";
    reject<std::logic_error>(stale, [&] { (void)work.close(scene.bound, scene.plan); });
    ++scene.bound.objects.object;
    reject<std::logic_error>(stale, [&] { draw(work); });
    --scene.bound.objects.object;
    vis::Occlusion replacement;
    scene.begin(owner, replacement);
    reject<std::logic_error>(stale, [&] { draw(work); });
    require(!issued, "Stale writer issued commands");
    draw(replacement);
    ++scene.bound.arguments.object;
    reject<std::logic_error>(stale, [&] { (void)replacement.close(scene.bound, scene.plan); });
    const auto old = owner.arguments;
    vis::Occlusion retry;
    scene.begin(owner, retry);
    require(owner.arguments != old, "Physical replacement needs a new generation");
    draw(retry);
    scene.plan.commands.resize(scene.plan.calls() + 1);
    reject<std::logic_error>("Invalid occlusion argument prefix", [&] { (void)retry.close(scene.bound, scene.plan); });
    scene.plan.commands.clear();
    owner.session.invalidate();
    reject<std::logic_error>(stale, [&] { (void)retry.close(scene.bound, scene.plan); });
    require(issued == 6, "Only accepted recordings dispatched");
}
} // namespace

int main() try {
    levels();
    rounds();
    clusterWalk();
    commands();
    refusals();
    std::cout << "Depth, recovery rounds, page views, cluster descent, retries, indirect limits and stale storage checks passed\n";
    return 0;
} catch (const std::exception& issue) {
    std::cerr << issue.what() << '\n';
    return 1;
}
