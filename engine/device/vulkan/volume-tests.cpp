// SPDX-License-Identifier: MIT
// A short burner spans a black wall. A cyan screen in front hides part of
// the flame. Advance by one fixed tick, pause and reproduce the first step.
#include "test-scene.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {
namespace gpu = engine::gpu;
namespace fs = std::filesystem;
using Technique = gpu::VolumeTechnique;

void check(const gpu::Config& config, const fs::path& output, unsigned samples, Technique technique) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "wall", .base = {0, 0, 0, 1}, .unlit = true},
                       {.name = "screen", .base = {0, 1, 1, 1}, .unlit = true}};
    auto& screen = scene.nodes[1].local;
    screen = glm::mat4(1);
    screen[0][0] = .06f;
    screen[1][1] = .3f;
    screen[3] = {.09f, 0, 1.5f, 1};
    scene.updateWorld();
    constexpr unsigned cells = 16384;
    const bool reduced = technique == Technique::reduced;
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .volumes = 1,
                            .volumeCells = cells,
                            .volumeTechnique = technique});
    const std::string profile = "volume-" + std::to_string(samples) + (reduced ? "-reduced-" : "-full-");
    std::printf("%s on %s\n", profile.c_str(), pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(0), .radiance = glm::vec3(0)};
    const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    // At 60 Hz a strength of two admits about 59% of the fuel in one
    // tick. Feed a lean, hot mixture so the first frame already contains
    // a luminous reaction front.
    const gpu::VolumeSource source{.a = {-.18f, -.21f, .6f},
                                   .b = {.18f, -.21f, .6f},
                                   .radius = .2f,
                                   .strength = 2,
                                   .fuel = .15f,
                                   .heat = 1.3f,
                                   .breakup = 0};
    gpu::Volume fire{.id = 7,
                     .lower = {-.4f, -.48f, .2f},
                     .upper = {.4f, 1.12f, 1},
                     .sources = std::span(&source, 1),
                     .turbulence = 0,
                     .roll = 0,
                     .flame = {.haze = 0},
                     .steady = true};
    const auto grid = gpu::detail::volumeCells(fire, reduced ? gpu::detail::reducedCells(cells) : cells);
    const auto draw = [&](const char* name, unsigned count, unsigned steps) {
        pipeline.draw(view, light, effects);
        const auto state = pipeline.volumeState();
        std::printf("%s%s technique %u, %u drawn, %u steps, %ux%ux%u, %llu bytes\n", profile.c_str(), name,
                    unsigned(state.technique), state.drawn, state.steps, state.cells.x, state.cells.y,
                    state.cells.z, static_cast<unsigned long long>(state.bytes));
        if (state.technique != technique || state.volumes != count || state.drawn != count ||
            state.steps != steps || state.slowed || state.reason.empty() == reduced ||
            (count && (state.cells != grid.count || !state.bytes)))
            throw std::runtime_error(profile + name + " unexpected volume state");
        pipeline.capture(output / (profile + name + ".png"));
    };
    pipeline.setVolumes({}, 0);
    draw("off", 0, 0);
    const auto list = std::span(&fire, 1);
    // A fresh volume takes a single step even when no time has elapsed.
    pipeline.setVolumes(list, 0);
    draw("first", 1, 1);
    pipeline.setVolumes(list, 1. / 60);
    draw("next", 1, 1);
    pipeline.setVolumes(list, 0);
    draw("hold", 1, 0);
    auto bad = fire;
    bad.upper.x = bad.lower.x;
    try {
        pipeline.setVolumes(std::span(&bad, 1), 0);
        throw std::runtime_error("A volume with a collapsed box was accepted");
    } catch (const std::invalid_argument&) {
        draw("rejected", 1, 0);
    }
    fire.reset = true;
    pipeline.setVolumes(list, 0);
    draw("reset", 1, 1);
    pipeline.setVolumes({}, 0);
    draw("clear", 0, 0);
}

struct TempCapture {
    fs::path path;
    ~TempCapture() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

std::vector<std::uint8_t> captureBytes(const gpu::Pipeline& pipeline, const fs::path& path) {
    pipeline.capture(path);
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open temporary volume capture " + path.string());
    std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>(in), {});
    if (bytes.empty())
        throw std::runtime_error("Temporary volume capture is empty");
    return bytes;
}

// The pane fills the view and writes depth. The far flame can only reach
// the camera through transmission. The near one must survive the reload.
void transmission(const gpu::Config& config, const fs::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "wall", .base = {0, 0, 0, 1}, .unlit = true},
                       {.name = "pane", .roughness = .05f}};
    scene.materials[1].lobes.transmission = 1;
    auto& pane = scene.nodes[1].local;
    pane = glm::mat4(1);
    pane[0][0] = 2;
    pane[1][1] = 1.5f;
    pane[3].z = 1.2f;
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .lobes = true,
                            .volumes = 2,
                            .volumeCells = 16384});
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(0), .radiance = glm::vec3(0)};
    const auto source = [](float x, float z) {
        return gpu::VolumeSource{.a = {x, -.12f, z},
                                 .b = {x, .06f, z},
                                 .radius = .14f,
                                 .strength = 2,
                                 .fuel = .15f,
                                 .heat = 1.3f,
                                 .breakup = 0};
    };
    const auto fire = [](unsigned id, const gpu::VolumeSource& burner) {
        return gpu::Volume{.id = id,
                           .lower = burner.a - glm::vec3(.3f),
                           .upper = burner.a + glm::vec3(.3f, .9f, .3f),
                           .sources = std::span(&burner, 1),
                           .turbulence = 0,
                           .roll = 0,
                           .flame = {.haze = 0},
                           .steady = true,
                           .reset = true};
    };
    const auto front = source(.28f, 1.85f), back = source(-.5f, .55f);
    const std::array fires{fire(1, front), fire(2, back)};
    const auto nearOnly = std::span(fires).first(1), farOnly = std::span(fires).last(1);
    const auto prefix = "volume-glass-" + std::to_string(samples) + "-";
    const auto draw = [&](const char* name, std::span<const gpu::Volume> list, bool opaque = false) {
        pipeline.setVolumes(list, 0);
        const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false, .disableLobes = opaque};
        pipeline.draw(view, light, effects);
        if (!pipeline.hasLobes() || pipeline.plainLobes() || pipeline.volumeState().drawn != list.size())
            throw std::runtime_error("Missing glass or smoke in transmission test");
        return captureBytes(pipeline, output / (prefix + name + ".png"));
    };
    const auto solid = draw("solid", {}, true);
    if (draw("blocked", farOnly, true) != solid)
        throw std::runtime_error("The far flame leaked through an opaque pane");
    const auto empty = draw("empty", {}), behind = draw("behind", farOnly);
    const auto inFront = draw("front", nearOnly), both = draw("both", fires);
    if (behind == empty || both == inFront)
        throw std::runtime_error("Transmission missed the flame behind the pane");
    if (inFront == empty || both == behind)
        throw std::runtime_error("Smoke in front of the pane disappeared");
    // The box centre sorts in front, but its fuel lies behind the pane.
    // A cached depth layer from the first group would expose it.
    const auto hidden = source(.5f, .65f);
    auto straddling = fires;
    straddling.front() = fire(1, hidden);
    straddling.front().upper.z = 2.45f;
    if (draw("clipped", straddling) != behind)
        throw std::runtime_error("Smoke reused depth from before the glass");
    if (draw("clear", {}) != empty)
        throw std::runtime_error("Smoke survived clearing the volume list");
    std::printf("Transmission %ux on %s preserved flames on both sides of glass\n", samples,
                pipeline.adapter().c_str());
}

// Consecutive offscreen + main frames with an active main volume following a
// lamp and an alternate offscreen camera with zero lamps and no visible
// volumes, returning to main each frame. Must match serialized draws.
void overlapOffscreen(const gpu::Config& config, const fs::path& output) {
    const TempCapture temp{output / ".overlap-volume-tmp.png"};
    const auto run = [&](bool serialize) {
        auto scene = gpu::test::receiverAndBlocker();
        scene.materials = {{.name = "wall", .base = {.35f, .35f, .35f, 1}},
                           {.name = "screen", .base = {0, 1, 1, 1}, .unlit = true}};
        auto& screen = scene.nodes[1].local;
        screen = glm::mat4(1);
        screen[0][0] = .06f;
        screen[1][1] = .3f;
        screen[3] = {.09f, 0, 1.5f, 1};
        scene.updateWorld();
        constexpr unsigned cells = 16384;
        gpu::Pipeline pipeline(scene, config,
                               {.shadowResolution = 128,
                                .sceneSamples = 1,
                                .photometric = true,
                                .volumes = 1,
                                .volumeCells = cells,
                                .volumeTechnique = Technique::full});
        const gpu::RenderTarget feed{96, 64};
        pipeline.setTargets({&feed, 1});
        auto mainView = gpu::test::camera(config);
        auto altView = mainView;
        altView.width = feed.width;
        altView.height = feed.height;
        altView.camera.eye = {0, 0, -2.5f};
        altView.camera.forward = {0, 0, -1};
        const gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(0), .radiance = glm::vec3(0)};
        const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
        const engine::render::lights::Light lamp{
            .position = {0, .1f, 1.1f}, .range = 4.f, .intensity = {2.f, 1.f, .4f}};
        const unsigned lampId = 0;
        const gpu::VolumeSource source{.a = {-.18f, -.21f, .6f},
                                       .b = {.18f, -.21f, .6f},
                                       .radius = .2f,
                                       .strength = 2,
                                       .fuel = .15f,
                                       .heat = 1.3f,
                                       .breakup = 0};
        const gpu::Volume fire{.id = 9,
                               .lower = {-.4f, -.48f, .2f},
                               .upper = {.4f, 1.12f, 1},
                               .sources = std::span(&source, 1),
                               .turbulence = 0,
                               .roll = 0,
                               .lamps = std::span(&lampId, 1),
                               .flame = {.haze = 0},
                               .steady = true};
        const auto list = std::span(&fire, 1);
        const auto grid = gpu::detail::volumeCells(fire, cells);

        // Warmup initializes the volume and lamp so capture is valid.
        pipeline.setLights(std::span(&lamp, 1));
        pipeline.setVolumes(list, 0);
        gpu::FrameStats::Totals mainStats{};
        pipeline.draw(mainView, light, effects, engine::render::ScenePolicy{}, nullptr, &mainStats);
        const auto initial = pipeline.volumeState();
        if (mainStats.views != 1 || mainStats.opaque.calls != 2 || initial.technique != Technique::full ||
            initial.volumes != 1 || initial.drawn != 1 || initial.steps != 1 || initial.slowed ||
            initial.cells != grid.count || !initial.bytes)
            throw std::runtime_error("Unexpected initial state in volume overlap test");
        const auto startPng = captureBytes(pipeline, temp.path);

        for (unsigned tick = 1; tick <= 4; ++tick) {
            pipeline.setLights({});
            altView.camera.eye.x = .05f * float(tick);
            altView.time = float(tick) / 60.f;
            gpu::FrameStats::Totals altStats{};
            pipeline.renderTo(0, altView, light, effects, engine::render::ScenePolicy{}, &altStats);
            const auto altState = pipeline.volumeState();
            if (altStats.views != 1 || altState.technique != Technique::full || altState.volumes != 1 ||
                altState.drawn != 0 || altState.cells != grid.count || !altState.bytes)
                throw std::runtime_error("Unexpected offscreen state in volume overlap test");
            if (serialize)
                pipeline.capture(temp.path);

            pipeline.setLights(std::span(&lamp, 1));
            screen[3].x = .09f + .02f * float(tick);
            scene.updateWorld();
            mainView.camera.eye.x = .01f * float(tick);
            mainView.time = float(tick) / 60.f;
            pipeline.setVolumes(list, 1. / 60);
            pipeline.draw(mainView, light, effects, engine::render::ScenePolicy{}, nullptr, &mainStats);
            const auto mainState = pipeline.volumeState();
            if (mainStats.views != 1 || mainStats.opaque.calls != 2 ||
                mainState.technique != Technique::full || mainState.volumes != 1 || mainState.drawn != 1 ||
                mainState.steps != 1 || mainState.slowed || mainState.cells != grid.count || !mainState.bytes)
                throw std::runtime_error("Unexpected main state in volume overlap test");
            if (serialize)
                pipeline.capture(temp.path);
        }
        return std::pair{startPng, captureBytes(pipeline, temp.path)};
    };

    const auto [overlappedStart, overlappedFinal] = run(false);
    const auto [serializedStart, serializedFinal] = run(true);
    if (overlappedStart != serializedStart)
        throw std::runtime_error("Volume overlap warmup diverged from serialized baseline");
    if (overlappedFinal == overlappedStart)
        throw std::runtime_error("Volume overlap output stayed on the initial frame");
    if (overlappedFinal != serializedFinal)
        throw std::runtime_error("Overlapped volume+offscreen output diverged from serialized path");
    std::puts("Overlapped volume and offscreen zero-lamp view matched serialized output");
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    check(config, argv[2], 1, Technique::full);
    check(config, argv[2], 4, Technique::full);
    check(config, argv[2], 1, Technique::reduced);
    transmission(config, argv[2], 1);
    transmission(config, argv[2], 4);
    overlapOffscreen(config, argv[2]);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Volume test failed. %s\n", error.what());
    return 1;
}
