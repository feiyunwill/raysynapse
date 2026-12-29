// SPDX-License-Identifier: MIT
// Same light, camera and motion on both native backends. See tests/vulkan-images.mjs.
#include "test-scene.hpp"
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

using gpu::test::camera;
using gpu::test::receiverAndBlocker;

void check(const gpu::Config& config, const fs::path& output, const std::string& profile,
           gpu::Quality quality) {
    auto scene = receiverAndBlocker();
    gpu::Pipeline pipeline(scene, config, quality);
    if (pipeline.tracing() || pipeline.rasterProfile().sceneSamples != quality.sceneSamples)
        throw std::runtime_error("Unexpected tracing or scene sample count in " + profile);
    std::printf("%s on %s, %u sample(s)\n", profile.c_str(), pipeline.adapter().c_str(),
                quality.sceneSamples);
    // The light casts the blocker's centre onto (-.25, -.0625, 0), clear of the blocker.
    const gpu::Lighting light{.ambient = glm::vec3(.08f), .direction = {1, .25f, 1}};
    gpu::Effects effects{.extent = 3, .indirect = 0, .reflections = 0, .shadows = false};
    auto view = camera(config);
    const auto draw = [&](unsigned tick, const char* name) {
        scene.nodes[1].local[3].x = .4f + .065f * float(tick);
        scene.updateWorld();
        view.camera.eye.x = .0125f * float(tick);
        view.time = float(tick) / 60;
        pipeline.draw(view, light, effects);
        const auto state = pipeline.temporalState();
        const bool temporal = view.sampling == render::Sampling::temporal;
        if (state.width != view.width || state.height != view.height || state.historyFrames != tick ||
            state.technique != (temporal ? gpu::TemporalTechnique::stock : gpu::TemporalTechnique::single))
            throw std::runtime_error("Unexpected temporal state in " + profile + " at tick " +
                                     std::to_string(tick));
        if (name)
            pipeline.capture(output / ("pipeline-" + profile + "-" + name + ".png"));
    };
    draw(0, "off");
    effects.shadows = true;
    draw(0, "on");
    view.sampling = render::Sampling::temporal;
    draw(0, "start");
    draw(1, nullptr);
    draw(2, "move");
    pipeline.reset();
    draw(0, "reset");
    view.sampling = render::Sampling::single;
    const auto resize = [&](unsigned width, unsigned height) {
        pipeline.resize(width, height);
        view.width = width;
        view.height = height;
        view.camera.aspect = float(width) / float(height);
    };
    resize(307, 209);
    draw(0, "resized");
    resize(config.width, config.height);
    draw(0, "restored");
}

void coverage(const gpu::Config& config, const fs::path& output) {
    auto scene = receiverAndBlocker();
    // Narrow white stripes. The holes contain magenta to reveal any colour bleed.
    scene.textures = {{"mask", 2, 1, 1, render::Format::srgb8, {255, 255, 255, 255, 255, 0, 255, 0}}};
    for (auto& vertex : scene.vertices)
        vertex.uv.x *= 5;
    scene.materials = {
        {.name = "stripes", .cutoff = .5f, .albedo = 0, .unlit = true},
        {.name = "far", .base = {0, 1, 0, .5f}, .blend = true, .unlit = true},
        {.name = "near", .base = {1, 0, 0, .7f}, .blend = true, .unlit = true},
    };
    scene.nodes[1].local = glm::mat4(1);
    scene.nodes[1].local[1][1] = .25f;
    scene.nodes[1].local[3].z = .2f;
    scene.nodes.push_back({"near", -1, scene.nodes[1].local});
    scene.nodes[2].local[3].z = .45f;
    scene.draws.push_back({2, 2, 0, 6, {-1, -1, 0}, {1, 1, 0}});
    scene.updateWorld();
    const gpu::Lighting light{.clear = {0, 0, 0, 1}};
    const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    const auto sample = [&](const char* name, bool perSample, bool separate) {
        gpu::Pipeline pipeline(scene, config,
                               {.shadowResolution = 128,
                                .sceneSamples = 4,
                                .photometric = true,
                                .sampleCutouts = perSample,
                                .separateCoverage = separate});
        gpu::FrameStats::Totals stats;
        pipeline.draw(camera(config), light, effects, render::ScenePolicy{}, nullptr, &stats);
        const auto calls = separate ? 4u : 2u;
        if (stats.views != 1 || stats.opaque.calls != 1 || stats.transparent.calls != calls)
            throw std::runtime_error(std::string("Incorrect transparent replay count in ") + name);
        std::printf("%s on %s, %llu ordered transparent draws\n", name, pipeline.adapter().c_str(),
                    static_cast<unsigned long long>(stats.transparent.calls));
        pipeline.capture(output / (std::string("pipeline-") + name + ".png"));
    };
    sample("cutout-off", false, false);
    sample("cutout-on", true, false);
    sample("separate", true, true);
}

void joint(const gpu::Config& config, const fs::path& output) {
    auto scene = receiverAndBlocker();
    // The light-facing slope is pale and the other is dark. Both passes
    // filter normals. Only the joint path samples albedo at the same taps.
    scene.textures = {
        {"slopes", 2, 1, 1, render::Format::rgba8, {240, 128, 188, 255, 15, 128, 188, 255}},
        {"pigment", 2, 1, 1, render::Format::srgb8, {255, 255, 255, 255, 64, 64, 64, 255}},
    };
    scene.materials[0].normal = 0;
    scene.materials[0].albedo = 1;
    for (auto& vertex : scene.vertices)
        vertex.uv.x *= 190;
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128, .photometric = true, .jointFiltering = true});
    const gpu::Lighting light{.ambient = glm::vec3(.08f), .direction = {1, .25f, 1}};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false, .filterNormals = true};
    const auto draw = [&](bool enabled, const char* name) {
        effects.jointFiltering = enabled;
        pipeline.draw(camera(config), light, effects);
        pipeline.capture(output / (std::string("pipeline-joint-") + name + ".png"));
    };
    draw(false, "off");
    draw(true, "on");
    draw(false, "reset");
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    check(config, argv[2], "stock", {});
    check(config, argv[2], "photo", {.photometric = true});
    check(config, argv[2], "photo4", {.sceneSamples = 4, .photometric = true});
    check(config, argv[2], "motion", {.photometric = true, .differentialMotion = true});
    coverage(config, argv[2]);
    joint(config, argv[2]);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Pipeline capture failed. %s\n", error.what());
    return 1;
}
