// SPDX-License-Identifier: MIT
// The 4x4 card projects to x=64..319, y=32..223. Each texel covers 64x48
// pixels. Padded source rows and overlapping writes exercise Pipeline::paint.
#include "test-scene.hpp"
#include <array>
#include <cstdio>
#include <string>

namespace {
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

void check(const gpu::Config& config, const fs::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "wall", .base = {.6f, .6f, .6f, 1}},
                       {.name = "card", .cutoff = .5f, .unlit = true, .shader = 0},
                       {.name = "film", .base = {1, 0, 0, .5f}, .blend = true, .unlit = true}};
    auto& card = scene.nodes[1].local;
    card = glm::mat4(1);
    card[0][0] = 1.2f;
    card[1][1] = .9f;
    card[3].z = .6f;
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 256,
                            .sceneSamples = samples,
                            .photometric = true,
                            .shadowPages = samples == 4 ? 1u : 0u,
                            .pageSize = 512,
                            .virtualGeometry = 0,
                            .occlusionCulling = false,
                            .shaders = {"painted"},
                            .hostPictures = {{4, 4, gpu::Picture::rgba8}, {4, 4, gpu::Picture::r8}},
                            // The edited scene later needs a blended draw and the host's other side.
                            .fixedMaterials = samples == 4,
                            .sunCache = false});
    if (samples == 4)
        pipeline.setSunCascades(1, 5);
    const auto profile = "material-" + std::to_string(samples) + "-";
    std::printf("%s on %s\n", profile.c_str(), pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{
        .clear = {0, 0, 0, 1}, .ambient = glm::vec3(.08f), .direction = {1, 0, 1}, .radiance = glm::vec3(4)};
    gpu::Effects effects{.extent = 3, .indirect = 0, .reflections = 0, .shadows = false};
    const auto draw = [&](const char* name) {
        scene.updateWorld();
        pipeline.draw(view, light, effects);
        pipeline.capture(output / (profile + name + ".png"));
    };
    draw("empty");
    const gpu::PictureRect middle{1, 1, 2, 2};
    std::array<std::uint8_t, 20> rgba{255, 32,  0,  96, 64,  255, 16, 128, 255, 255,
                                      255, 255, 16, 0,  255, 40,  0,  128, 64,  255};
    if (pipeline.paint(0, middle, rgba, 3) != 16)
        throw std::runtime_error("Wrong RGBA paint byte count");
    rgba.fill(0); // The caller can reuse its storage immediately.
    draw("colour");
    std::array<std::uint8_t, 6> mask{0, 255, 0, 0, 64, 192};
    if (pipeline.paint(1, middle, mask, 4) != 4)
        throw std::runtime_error("Wrong R8 paint byte count");
    mask.fill(0);
    draw("mask");
    pipeline.paint(0, {0, 3, 1, 1}, std::array<std::uint8_t, 4>{128, 0, 0, 0});
    pipeline.paint(1, {0, 3, 1, 1}, std::array<std::uint8_t, 1>{255});
    pipeline.paint(1, {0, 3, 1, 1}, std::array<std::uint8_t, 1>{32});
    draw("corner");
    const auto reject = [&](unsigned slot, gpu::PictureRect rect, unsigned stride) {
        try {
            pipeline.paint(slot, rect, mask, stride);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Invalid paint request changed a picture");
    };
    reject(2, middle, 4);
    reject(1, {3, 1, 2, 2}, 4);
    reject(1, middle, 1);
    reject(0, middle, 3);
    draw("rejected");
    scene.materials[1].parameters.x = 1;
    draw("filtered");
    scene.materials[1].parameters = {0, 0, 1, 0};
    draw("swapped");
    scene.materials[1].parameters = {};
    scene.materials[1].shader = -1;
    draw("stock");
    scene.materials[1].shader = 0;
    draw("painted");

    // Grow the scene after the upload, then cover the top left changed
    // texel with an ordinary blended draw independent of the host shader.
    glm::mat4 film(1);
    film[0][0] = film[1][1] = .1f;
    film[3] = {-.1875f, .140625f, 1.5f, 1};
    scene.nodes.push_back({"film", -1, film});
    scene.nodes.back().visible = false;
    scene.draws.push_back({2, 2, 0, 6, {-1, -1, 0}, {1, 1, 0}});
    scene.indices.insert(scene.indices.end(), {0, 2, 1, 0, 3, 2});
    scene.nodes.push_back({"back", -1, scene.nodes[1].local});
    scene.nodes.back().visible = false;
    scene.draws.push_back({3, 1, 6, 6, {-1, -1, 0}, {1, 1, 0}});
    scene.updateWorld();
    const engine::render::SceneEdit::Range extra{6, 6};
    pipeline.edit({.indices = {&extra, 1}});
    draw("grown");
    scene.nodes[2].visible = true;
    draw("blend");
    scene.nodes[2].visible = false;
    // The reversed winding shares the same material. D3D12 snapshots
    // sidedness at the last scene edit. Exercise the live change on Vulkan
    // and compare to the explicitly refreshed D3D12 material.
    scene.nodes[1].visible = false;
    draw("wall");
    scene.nodes[3].visible = true;
    draw("culled");
    scene.materials[1].doubleSided = true;
#ifndef ENGINE_EXPERIMENTAL_VULKAN
    pipeline.edit({});
#endif
    draw("two-sided");
    scene.materials[1].doubleSided = false;
#ifndef ENGINE_EXPERIMENTAL_VULKAN
    pipeline.edit({});
#endif
    draw("one-sided");
    scene.nodes[1].visible = true;
    scene.nodes[3].visible = false;
    effects.shadows = true;
    draw("solid");
    scene.materials[1].parameters.y = 1;
    draw("holes");
    if (samples == 4 && (!pipeline.shadowStats().updates || !pipeline.shadowStats().sunCascades))
        throw std::runtime_error("Painted holes did not update the shadow page");
    scene.materials[1].parameters.y = 0;
    effects.shadows = false;
    draw("restored");
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    check(config, argv[2], 1);
    check(config, argv[2], 4);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Material test failed. %s\n", error.what());
    return 1;
}
