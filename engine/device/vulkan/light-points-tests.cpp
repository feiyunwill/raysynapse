// SPDX-License-Identifier: MIT
// A card moves across a grey wall. The automatic horizon pass must shade its
// current position even on the first frame. The emitter faces away from the
// camera, so only probe light can give the wall a warm tint.
#include "test-scene.hpp"
#include <cstdio>
#include <string>
#include <utility>

namespace {
namespace gpu = engine::gpu;
namespace fs = std::filesystem;
using Mode = gpu::LightPoints;
using Tier = gpu::OcclusionQuality;

void check(const gpu::Config& config, const fs::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    // Submit the near card first. A camera that fails to restore depth writes
    // after a full prepass will let the wall overwrite it on the next plain view.
    std::swap(scene.draws[0], scene.draws[1]);
    scene.preserveOpaqueOrder = true;
    scene.materials[1].base = {0, 0, 0, 1};
    scene.materials[1].doubleSided = true;
    scene.materials.push_back({.name = "panel", .emissive = {7, 1, 0}});
    glm::mat4 panel(1);
    panel[0][0] = -.55f;
    panel[1][1] = .65f;
    panel[2][2] = -1;
    panel[3] = {-.82f, 0, 1.1f, 1};
    scene.nodes.push_back({"panel", -1, panel});
    scene.draws.push_back({2, 2, 0, 6, {-1, -1, 0}, {1, 1, 0}});
    auto& block = scene.nodes[1].local;
    block = glm::mat4(1);
    block[0][0] = .26f;
    block[1][1] = .42f;
    block[3] = {.58f, .12f, .2f, 1};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .reversedDepth = samples == 4,
                            .shadowPages = 1,
                            .pageSize = 256,
                            .virtualGeometry = 0,
                            .occlusionCulling = false,
                            .ambientOcclusion = true,
                            .sunCache = false,
                            .diffuseGrid = true,
                            .diffuseDraws = 8});
    pipeline.setSunCascades(1, 5);
    const std::string profile = "points-" + std::to_string(samples) + "-";
    std::printf("Light points %ux on %s\n", samples, pipeline.adapter().c_str());
    auto view = gpu::test::camera(config);
    gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(1), .radiance = glm::vec3(0)};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    const auto draw = [&](const char* name, gpu::LightPointState expected, bool traced = false) {
        scene.updateWorld();
        pipeline.draw(view, light, effects);
        const auto points = pipeline.lightPoints();
        const auto bytes = pipeline.diffuseBytes();
        const auto layout = gpu::detail::pointLayout(view.width, view.height);
        const auto technique =
            effects.indirect > 0 ? gpu::DiffuseTechnique::probes : gpu::DiffuseTechnique::off;
        std::printf("%s%s probes %u, occlusion %u, traced %u, %llu bytes\n", profile.c_str(), name,
                    unsigned(points.probes), unsigned(points.occlusion), unsigned(pipeline.occlusionTraced()),
                    static_cast<unsigned long long>(bytes));
        if (points != expected || pipeline.occlusionTraced() != traced ||
            pipeline.diffuseLight() != technique || pipeline.diffuseLimited())
            throw std::runtime_error(profile + name + " used the wrong light or occlusion path");
        if (effects.indirect > 0 ? bytes <= layout.bytes()
                                 : bytes != (expected.occlusion ? layout.bytes() : 0))
            throw std::runtime_error(profile + name + " miscounted light point storage");
        pipeline.capture(output / (profile + name + ".png"));
    };
    draw("off", {});
    effects.ambientOcclusion = {.enabled = true, .radius = .6f, .quality = Tier::high};
    draw("first", {.occlusion = true});
    block[3].x = -.58f;
    draw("move", {.occlusion = true});
    effects.ambientOcclusion.enabled = false;
    draw("clear", {});
    block[3].x = .58f;
    effects.ambientOcclusion.enabled = true;
    effects.lightPoints = Mode::everyPixel;
    draw("cold", {});
    draw("warm", {});
    effects.lightPoints = Mode::automatic;
    // Without probes the traced request falls back to the high horizon tier.
    effects.ambientOcclusion.quality = Tier::traced;
    draw("fallback", {.occlusion = true});
    const auto resize = [&](unsigned width, unsigned height) {
        pipeline.resize(width, height);
        view.width = width;
        view.height = height;
        view.camera.aspect = float(width) / float(height);
    };
    resize(307, 209);
    draw("resized", {.occlusion = true});
    effects.ambientOcclusion.enabled = false;
    draw("small", {});
    resize(config.width, config.height);
    light.ambient = glm::vec3(0);
    draw("dark", {});
    effects.indirect = 1;
    effects.diffuseLight = gpu::DiffuseLight::probes;
    draw("probes", {.probes = true});
    effects.ambientOcclusion = {.enabled = true, .radius = .6f, .quality = Tier::high};
    draw("both", {.probes = true, .occlusion = true});
    effects.lightPoints = Mode::everyPixel;
    draw("pixel", {});
    // At 384x256 the probes use points, but the contact rays start at every pixel.
    effects.lightPoints = Mode::automatic;
    effects.ambientOcclusion.quality = Tier::traced;
    draw("trace", {.probes = true}, true);
    effects.indirect = 0;
    light.ambient = glm::vec3(1);
    draw("restored", {.occlusion = true});
    if (samples == 1) {
        resize(641, 360);
        effects.indirect = 1;
        // Just beyond the threshold, contact should read the fresh field on
        // a cut and its history on the next draw.
        draw("cut", {.probes = true, .occlusion = true}, true);
        draw("hold", {.probes = true, .occlusion = true}, true);
    }
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    check(config, argv[2], 1);
    check(config, argv[2], 4);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Light point test failed. %s\n", error.what());
    return 1;
}
