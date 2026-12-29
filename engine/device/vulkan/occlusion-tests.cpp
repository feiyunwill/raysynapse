// SPDX-License-Identifier: MIT
// A card 20 cm in front of a receiver. It contributes to camera depth only,
// so the ambient and sun contact effects can be measured independently.
#include "test-scene.hpp"
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace fs = std::filesystem;

struct CameraOnly : render::ScenePolicy {
    void configure(unsigned, const render::Material&, render::DrawStyle& style) const {
        style.castsShadow = false;
    }
};

void check(const gpu::Config& config, const fs::path& output, unsigned samples, bool contact) {
    auto scene = gpu::test::receiverAndBlocker();
    auto& block = scene.nodes[1].local;
    block = glm::mat4(1);
    block[0][0] = .26f;
    block[1][1] = .42f;
    block[3] = {.12f, .12f, .2f, 1};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .shadowPages = contact ? 1u : 0u,
                            .pageSize = 256,
                            .virtualGeometry = 0,
                            .occlusionCulling = false,
                            .ambientOcclusion = !contact,
                            .contactShadows = contact,
                            .sunCache = false});
    if (contact)
        pipeline.setSunCascades(1, 5);
    const std::string profile = contact ? "contact" : samples == 1 ? "ambient" : "ambient4";
    std::printf("%s on %s\n", profile.c_str(), pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.ambient = glm::vec3(contact ? .08f : 1.f),
                              .direction = {1, .15f, .65f},
                              .radiance = glm::vec3(contact ? 4.f : 0.f)};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = contact};
    const auto draw = [&](bool enabled, const char* name) {
        if (contact)
            effects.contactShadows = {.enabled = enabled, .thickness = .015f, .lamps = 0};
        else
            effects.ambientOcclusion = {
                .enabled = enabled, .radius = .6f, .quality = gpu::OcclusionQuality::high};
        // The ambient field from frame N is read during shading on frame N+1.
        for (unsigned i = 0; i < 3; ++i)
            pipeline.draw(view, light, effects, CameraOnly{});
        if (pipeline.contactShadows() != (contact && enabled) || pipeline.contactLamps() ||
            pipeline.occlusionTraced() || (contact && !pipeline.shadowStats().sunCascades))
            throw std::runtime_error("Unexpected shadow or occlusion path in " + profile);
        pipeline.capture(output / ("occlusion-" + profile + "-" + name + ".png"));
    };
    draw(false, "off");
    draw(true, "on");
    draw(false, "reset");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        throw std::invalid_argument("Supply the staged shader directory and an output directory");
    std::filesystem::create_directories(argv[2]);
    const gpu::Config config{.width = 384, .height = 256, .shaderDirectory = argv[1]};
    check(config, argv[2], 1, false);
    check(config, argv[2], 4, false);
    check(config, argv[2], 1, true);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Occlusion test failed. %s\n", error.what());
    return 1;
}
