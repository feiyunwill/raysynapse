// SPDX-License-Identifier: MIT
// The back of the emitter faces the camera. Only its bounced light reaches
// the white receiver, with the sun, ambient term and direct lamps off.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;
using Mode = gpu::DiffuseLight;
using Technique = gpu::DiffuseTechnique;

void check(const gpu::Config& config, const fs::path& output) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "receiver"}, {.name = "panel", .emissive = {7, 1, 0}}};
    auto& panel = scene.nodes[1].local;
    panel = glm::mat4(1);
    panel[0][0] = -.55f;
    panel[1][1] = .65f;
    panel[2][2] = -1;
    panel[3] = {-.82f, 0, 1.1f, 1};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .photometric = true,
                            .ambientOcclusion = true,
                            .diffuseGrid = true,
                            .diffuseDraws = 8});
    std::printf("Diffuse lighting on %s\n", pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(0), .radiance = glm::vec3(0)};
    gpu::Effects effects{.indirect = 0,
                         .reflections = 0,
                         .shadows = false,
                         .lightPoints = gpu::LightPoints::everyPixel,
                         .diffuseSamples = 4};
    const auto draw = [&](Mode mode, const char* name) {
        effects.diffuseLight = mode;
        effects.indirect = mode == Mode::off ? 0.f : 1.f;
        pipeline.draw(view, light, effects);
        const auto technique = pipeline.diffuseLight();
        const auto expected = mode == Mode::off      ? Technique::off
                              : mode == Mode::probes ? Technique::probes
                                                     : Technique::surface;
        const auto bytes = pipeline.diffuseBytes();
        std::printf("%s: technique %u, %llu bytes, limited %u\n", name, unsigned(technique),
                    static_cast<unsigned long long>(bytes), unsigned(pipeline.diffuseLimited()));
        if (technique != expected || pipeline.diffuseLimited() || (mode != Mode::off && !bytes) ||
            pipeline.lightPoints().probes)
            throw std::runtime_error(std::string("Unexpected diffuse light path in ") + name);
        pipeline.capture(output / (std::string("diffuse-") + name + ".png"));
    };
    draw(Mode::off, "off");
    draw(Mode::low, "low");
    draw(Mode::shared, "shared");
    const auto surfaceBytes = pipeline.diffuseBytes();
    draw(Mode::shared, "retained");
    panel[3].x = .82f;
    scene.updateWorld();
    draw(Mode::shared, "moved");
    panel[3].x = -.82f;
    scene.updateWorld();
    draw(Mode::probes, "probes");
    if (pipeline.diffuseBytes() <= surfaceBytes)
        throw std::runtime_error("Probe snapshot is missing from diffuse storage");
    draw(Mode::off, "restored");
}

// Two fresh views follow identical probe schedules. The dark, two-sided
// card stands 20 cm in front of the receiver and blocks incoming sky light.
void contact(const gpu::Config& config, const fs::path& output, bool enabled) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials[1].base = {0, 0, 0, 1};
    scene.materials[1].doubleSided = true;
    auto& block = scene.nodes[1].local;
    block = glm::mat4(1);
    block[0][0] = .26f;
    block[1][1] = .42f;
    block[3] = {.12f, .12f, .2f, 1};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .photometric = true,
                            .ambientOcclusion = true,
                            .diffuseGrid = true,
                            .diffuseDraws = 8});
    const gpu::Lighting light{.ambient = glm::vec3(1), .radiance = glm::vec3(0)};
    gpu::Effects effects{.indirect = 1,
                         .reflections = 0,
                         .shadows = false,
                         .diffuseLight = Mode::probes,
                         .lightPoints = gpu::LightPoints::everyPixel};
    effects.ambientOcclusion = {.enabled = enabled, .quality = gpu::OcclusionQuality::traced};
    auto view = gpu::test::camera(config);
    const std::string prefix = enabled ? "diffuse-contact-" : "diffuse-control-";
    for (unsigned tick = 0; tick < 3; ++tick) {
        view.time = float(tick) / 60;
        pipeline.draw(view, light, effects);
        if (pipeline.diffuseLight() != Technique::probes || pipeline.occlusionTraced() != enabled ||
            pipeline.lightPoints() != gpu::LightPointState{} || pipeline.diffuseLimited())
            throw std::runtime_error("Expected per-pixel probes with the selected contact setting");
        pipeline.capture(output / (prefix + std::to_string(tick) + ".png"));
    }
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = engine::gpu::test::captureConfig(argc, argv);
    check(config, argv[2]);
    contact(config, argv[2], false);
    contact(config, argv[2], true);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Diffuse lighting: %s\n", e.what());
    return 1;
}
