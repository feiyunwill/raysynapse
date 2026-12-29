// SPDX-License-Identifier: MIT
// A short burner spans a black wall. A cyan screen in front hides part of
// the flame. Advance by one fixed tick, pause and reproduce the first step.
#include "test-scene.hpp"
#include <cstdio>
#include <span>
#include <string>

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
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    check(config, argv[2], 1, Technique::full);
    check(config, argv[2], 4, Technique::full);
    check(config, argv[2], 1, Technique::reduced);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Volume test failed. %s\n", error.what());
    return 1;
}
