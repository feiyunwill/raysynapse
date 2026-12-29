// SPDX-License-Identifier: MIT
// A narrow card casts a shadow on a sheet that spreads red farther than
// green or blue. Its shadow moves independently of the visible silhouette.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace fs = std::filesystem;
using Mode = gpu::ScatterMode;

void check(const gpu::Config& config, const fs::path& output, unsigned samples, bool independent) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials[0].base = {.65f, .52f, .42f, 1};
    scene.materials[0].lobes = {.scatter = 1, .scatterDistance = {.075f, .018f, .005f}};
    if (independent) {
        // Force separate maps with no change to the specular response.
        // Both backends draw edge scattering without the blur reservation.
        scene.textures = {{"white", 1, 1, 1, render::Format::srgb8, {255, 255, 255, 255}},
                          {"wide", 2, 1, 1, render::Format::rgba8, {0, 0, 0, 255, 0, 0, 0, 255}}};
        scene.materials[0].lobes.specularColourMap = 0;
        scene.materials[0].lobes.specularMap = 1;
    }
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 512,
                            .sceneSamples = samples,
                            .photometric = true,
                            .lobes = true,
                            .scatterBlur = !independent});
    const auto prefix = "scatter-" + std::to_string(samples) + "-";
    std::printf("Scattering %ux on %s\n", samples, pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1},
                              .ambient = glm::vec3(.04f),
                              .direction = {1, .25f, 1},
                              .radiance = {3.6f, 3.8f, 4}};
    gpu::Effects effects{.extent = 3, .indirect = 0, .reflections = 0};
    const auto draw = [&](const char* name, Mode expected) {
        scene.updateWorld();
        pipeline.draw(view, light, effects);
        if (pipeline.scatterMode() != expected || pipeline.plainLobes())
            throw std::runtime_error(prefix + name + " unexpected scatter mode");
        pipeline.capture(output / (prefix + name + ".png"));
    };
    if (independent) {
        draw("independent", Mode::edge);
        return;
    }
    effects.disableLobes = true;
    draw("stock", Mode::none);
    effects.disableLobes = false;
    effects.scatterBlur = false;
    draw("edge", Mode::edge);
    effects.scatterBlur = true;
    draw("blur", Mode::blur);
    scene.nodes[1].local[3].x = -.4f;
    draw("moved", Mode::blur);
    effects.scatterBlur = false;
    draw("moved-edge", Mode::edge);
    effects.disableLobes = true;
    draw("moved-stock", Mode::none);
    effects.disableLobes = false;
    effects.scatterBlur = true;
    scene.nodes[1].local[3].x = .4f;
    draw("restored", Mode::blur);
    effects.scatterBlur = false;
    draw("fallback", Mode::edge);
    effects.disableLobes = true;
    draw("off", Mode::none);
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    check(config, argv[2], 1, false);
    check(config, argv[2], 4, false);
    check(config, argv[2], 1, true);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Scattering test failed. %s\n", error.what());
    return 1;
}
