// SPDX-License-Identifier: MIT
#include "../../passes/pages.hpp"
#include "../../passes/lighting.hpp"
#include "../../transport.hpp"
#include <iostream>

namespace {
using namespace engine::gpu;
using passes::pages::Batch;
using engine::render::shadows::Still;
using engine::render::shadows::Update;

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
    throw std::runtime_error("Expected a refused lighting pass");
}

void pages() {
    constexpr std::array words{256u, 0u, 0u, 0u};
    clusters::Lists lists;
    lists.changes = {{.slot = 3},                                        // Clear even without casters.
                     {.slot = 0, .draws = {5}, .still = Still::draw, .movers = {1}},
                     {.slot = 2, .still = Still::save, .movers = {6}},
                     {.slot = 1, .still = Still::load}};                 // The last mover left.
    auto& changes = lists.changes;
    changes[3].matrix = glm::mat4(3);
    const Batch all(words, changes, 256, 4, true);
    std::string events;
    const auto record = [&](const Batch& batch) {
        batch.record([&](size_t change, const Update& page, std::span<const unsigned> ids, bool clear) {
            require(&page == &changes.at(change), "Change index confused with layer");
            events += clear ? "C" : "M";
            events += std::to_string(page.slot);
            if (!ids.empty())
                events += std::to_string(ids.front());
        }, [&](const Batch& transfer) {
            transfer.copies([&](unsigned layer, bool save) {
                events += save ? "S" : "L";
                events += std::to_string(layer);
            });
        });
    };
    const auto pick = [&](unsigned turn) { events += "P" + std::to_string(turn); };
    all.turns(nullptr, pick, record);
    require(events == "C3C05S0S2L1M01M26" && all.draws() == 3, "Static saves, loads and mover order");
    events.clear();
    all.layers([&](size_t, const auto&, const Batch& one) { record(one); });
    require(events == "C3C05S0M01S2M26L1", "Per-layer encoding");
    events.clear();
    reject("Stale shadow cluster schedule", [&] { all.turns(&lists, pick, record); });
    clusters::Lists skipped;
    skipped.changes = changes;
    skipped.page(1, 0, 4096);
    const Batch incomplete(words, skipped.changes, 256, 4, true);
    reject("Incomplete shadow cluster schedule", [&] { incomplete.turns(&skipped, pick, record); });
    lists.page(0, 0, 4096);
    lists.page(2, 0, 4096, 100000);
    lists.parts[2].seeds.emplace_back(1u);
    all.turns(&lists, pick, record);
    require(events == "C3C05S0M01P2S2L1M26", "Inactive first turn and active second turn");
    unsigned next = 0;
    all.constants<detail::PageFrame>(5.f, 3.f, [&](size_t i, unsigned layer, const detail::PageFrame& frame) {
        require(next++ == i && changes[i].slot == layer && changes[i].matrix == frame.matrix &&
                    frame.motion == glm::vec4(5, 3, 0, 0), "Per-view page constants");
    });
    require(next == 4, "Missing changed constants");

    events.clear();
    Batch(words, {}, 256, 1, false).turns(nullptr, pick, record);
    constexpr auto pool = "Shadow page schedule does not fit the pool";
    constexpr auto copy = "Invalid shadow page copy";
    reject(pool, [&] { record(Batch(words, changes, 256, 3, true)); });
    reject(pool, [&] { record(Batch(words, changes, 128, 4, true)); });
    reject(copy, [&] { record(Batch(words, changes, 256, 4, false)); });
    changes[0].slot = 1;
    reject("Invalid or repeated shadow layer", [&] { record(Batch(words, changes, 256, 4, true)); });
    changes[0].slot = 4;
    reject("Invalid or repeated shadow layer", [&] { record(Batch(words, changes, 256, 4, true)); });
    changes[0].slot = 3;
    changes[0].movers.push_back(4);
    reject(copy, [&] { record(Batch(words, changes, 256, 4, true)); });
    require(events.empty(), "Cached or rejected pages reached recording");
}
namespace li = passes::lighting;

void diffuse() {
    constexpr std::array kernels{'S', 'A', 'B', 'F', 'W', 'P', 'C'};
    std::string calls;
    const auto run = [&](char program, unsigned groups, bool after) {
        require(after == !calls.empty(), "Missing or redundant storage barrier");
        require(groups == (std::string_view("WPC").contains(program) ? 65u : 2u), "Wrong grid dispatch");
        calls += program;
    };
    const li::Bounce broad(65, 0, true);
    require(!broad.record(kernels, false, run) && calls == "WABABF", "Surface grid propagation");
    calls.clear();
    broad.traced(true).record(kernels, false, run);
    require(calls == "SABABF", "Ray query uses narrow capture groups");
    calls.clear();
    const li::Bounce probes(65, 3, false);
    require(probes.record(kernels, false, run) == 65u * 268 * 4 && calls == "CPCPCP", "Missing probe snapshot");
    calls.clear();
    require(!probes.record(kernels, true, run), "Reused view reserved snapshot work");
    li::Bounce(0, 0, false).record(kernels, false, run);
    reject("Invalid diffuse update schedule", [&] { li::Bounce(65, 33, false).record(kernels, false, run); });
    reject<std::length_error>("Diffuse grid exceeds the compute dispatch limit",
                              [&] { li::Bounce(65, 1, false, 64).record(kernels, false, run); });
    require(calls.empty(), "Disabled, reused or rejected bounce reached dispatch");
    const auto start = detail::probeSchedule(0, 32, true, false, 0);
    li::Bounce(65, start.passes, false).record(kernels, false, run);
    require(calls.size() == 64, "First probe settle");
    calls.clear();
    const auto reset = detail::probeSchedule(0, 0, true, false, 0);
    const auto refill = detail::probeSchedule(1, 0, false, false, reset.refill);
    li::Bounce(65, refill.passes, false).record(kernels, false, run);
    require(calls == "CPCPCPCP", "Camera cut refill");
}

void uploads() {
    constexpr unsigned trees = engine::render::lights::MAX_BYTES + engine::render::shadows::MAX_BYTES + 65536;
    constexpr unsigned grid = trees + 512, scratch = grid + 128;
    std::array<unsigned, 36> words{};
    std::array<unsigned, 8> geometry{};
    const li::Upload upload(words, 4, trees, grid, scratch, geometry, grid - 32);
    require(upload.bytes() == 176 && upload.prefixBytes() == 16 && upload.gridAddress(12, 16) == grid + 32,
            "CPU staging and GPU tree layout");
    unsigned next = 0;
    const auto copy = [&](auto data, size_t cursor, rhi::ByteRange range) {
        constexpr std::array<rhi::ByteRange, 3> wanted{{{0, 16}, {grid, 128}, {grid - 32, 32}}};
        constexpr std::array<size_t, 3> offsets{0, 16, 144};
        require(cursor == offsets.at(next) && wanted.at(next) == range && data.size_bytes() == range.size,
                "Noncontiguous staging or wrong light subrange");
        ++next;
    };
    reject<std::length_error>("Light upload exceeds buffer capacity", [&] { upload.record(scratch - 1, copy); });
    upload.checkPatches(14, 8, 29);
    reject("Light patch outside the diffuse grid", [&] { upload.checkPatches(14, 8, 38); });
    reject("Light patch outside the diffuse grid", [&] { (void)upload.gridAddress(3); });
    reject("Light patch outside the diffuse grid", [&] { (void)upload.gridAddress(21, 16); });
    reject("Invalid diffuse grid offset", [&] { li::Upload(words, 37, trees, grid, scratch, {}, 0).record(scratch, copy); });
    for (auto address : {trees - 4, trees + 1, grid - 28})
        reject<std::length_error>("Diffuse upload exceeds its reservation", [&] {
            li::Upload(words, 4, trees, grid, scratch, geometry, address).record(scratch, copy);
        });
    require(!next, "Invalid upload staged partial data");
    upload.record(scratch, copy);
    require(next == 3, "Missing changed tree suffix");
    next = 0;
    li::Upload(words, 4, trees, grid, scratch, {}, 0).record(scratch, copy);
    require(next == 2, "Unchanged tree must remain resident");
    next = 0;
    li::Upload(std::span(words).first(4), 0, 0, 0, 0, {}, 0).record(16, copy);
    require(next == 1, "Local lights only");
}
constexpr li::Room pointRoom{1024, 4096, 4096 + 161ull * 91 * 2 * 13 * 4};

void lightPoints() {
    Effects effects;
    constexpr glm::uvec2 size{641, 361};
    constexpr auto bytes = 161ull * 91 * 2 * 13 * 4;
    constexpr auto room = pointRoom;
    AmbientOcclusion shade{.enabled = true};
    unsigned depthChecks = 0;
    bool covered = true;
    const auto select = [&](bool probes, bool available = true, li::Room budget = pointRoom) {
        return li::points(effects, size, shade, available, probes, true, budget, [&] {
            ++depthChecks;
            return covered;
        });
    };
    const auto dispatch = [](const li::Points& work) {
        std::string calls;
        work.draws().record('P', 'B', 'H', 'F', [&](char kernel, glm::uvec2 groups, unsigned layers, bool after) {
            require(groups == glm::uvec2{21, 12} && layers == (kernel == 'P' ? 1u : 2u), "Light point launch shape");
            require(after == !calls.empty(), "Light point storage barrier");
            calls += kernel;
        });
        return calls;
    };
    require(dispatch(select(true, false)).empty(), "Unavailable point programs");
    effects.lightPoints = LightPoints::everyPixel;
    require(dispatch(select(true)).empty(), "Forced per-pixel comparison");
    effects.lightPoints = LightPoints::automatic;
    effects.jointFiltering = true;
    require(dispatch(select(true)).empty(), "Joint filtering fallback");
    effects.jointFiltering = false;
    effects.finish.debug = Finish::layers;
    require(dispatch(select(true)).empty() && !depthChecks, "Disabled points inspected scene depth");
    effects.finish.debug = 0;
    const auto full = select(true);
    require(full.bytes == bytes && full.selected == LightPointState{true, true} && dispatch(full) == "PBHF",
            "Complete probe and horizon schedule");
    require(dispatch(select(false)) == "PHF", "Horizon without probes");
    covered = false;
    require(dispatch(select(true)) == "PB" && dispatch(select(false)).empty(), "Cutout depth fallback");
    covered = true;
    require(dispatch(select(true, true, {1024, 4096, room.limit - 1})).empty(), "Budget checked against today's prefix");
    require(dispatch(select(true, true, {1025, 4096, room.limit})).empty(), "Unaligned first word");
    require(dispatch(select(true, true, {4100, 4096, room.limit})).empty(), "Out-of-bounds point tail");
    shade.quality = OcclusionQuality::traced;
    const auto traced = select(true);
    require(traced.traced && traced.selected.occlusion && dispatch(traced) == "PB", "Traced occlusion filtered twice");
    require(dispatch(select(false)) == "P", "Traced points still need placement");
    depthChecks = 0;
    const auto small = li::points(effects, {640, 360}, shade, true, false, true, room,
                                  [&] { ++depthChecks; return true; });
    require(!small.bytes && !depthChecks, "Small view must trace per pixel");
}
} // namespace

int main() try {
    pages();
    diffuse();
    uploads();
    lightPoints();
    std::cout << "Shadow pages, light uploads, probe and surface schedules, light points and fallback checks passed\n";
} catch (const std::exception& issue) {
    std::cerr << issue.what() << '\n';
    return 1;
}
