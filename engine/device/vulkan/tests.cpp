// SPDX-License-Identifier: MIT
// Compile this same offscreen check against the native reference and Vulkan.
#include "../../render/renderer.hpp"
#include "test-scene.hpp"
#ifdef ENGINE_VULKAN
#include "cache.hpp"
#include <cinttypes>
#endif
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

render::Scene cards() {
    render::Scene scene;
    scene.vertices = {
        {{-1, -1, 0}, {0, 0, 1}, {0, 1}, {1, 0, 0, 1}, glm::vec4(1)},
        {{1, -1, 0}, {0, 0, 1}, {1, 1}, {1, 0, 0, 1}, glm::vec4(1)},
        {{1, 1, 0}, {0, 0, 1}, {1, 0}, {1, 0, 0, 1}, glm::vec4(1)},
        {{-1, 1, 0}, {0, 0, 1}, {0, 0}, {1, 0, 0, 1}, glm::vec4(1)},
    };
    scene.indices = {0, 1, 2, 0, 2, 3};
    // Red above blue, yellow below the hole. The last four bytes are the 1x1 mip.
    scene.textures = {
        {"corners", 2, 2, 2, render::Format::srgb8, {255, 0,   0,   255, 0, 255, 0,   0,   0,   0,
                                                     255, 255, 255, 255, 0, 255, 188, 188, 137, 191}},
        {"sprite", 1, 1, 1, render::Format::srgb8, {145, 79, 191, 255}},
    };
    scene.materials = {
        {.name = "front", .base = {1, .2f, .04f, 1}},
        {.name = "back", .cutoff = .5f, .albedo = 0, .unlit = true},
        {.name = "strip", .base = {0, 1, 1, .5f}, .blend = true, .unlit = true},
    };
    const auto card = [&](unsigned material, glm::vec3 center, glm::vec2 half) {
        const auto id = static_cast<unsigned>(scene.nodes.size());
        auto& transform = scene.nodes.emplace_back().local;
        transform[0][0] = half.x;
        transform[1][1] = half.y;
        transform[3] = {center, 1};
        scene.draws.push_back({id, material, 0, 6, {-1, -1, 0}, {1, 1, 0}});
    };
    // Draw the foreground first. The two back cards can share a run starting at instance 1.
    // The cyan strip blends over the cards and clear colour, behind the foreground.
    card(0, {-.32f, .12f, .4f}, {.22f, .36f});
    card(1, {-.6f, .11f, 0}, {.52f, .65f});
    card(1, {.6f, -.11f, 0}, {.52f, .65f});
    card(2, {0, .08f, .2f}, {1.25f, .10f});
    card(0, {8, 0, 0}, {.5f, .5f}); // Only a GPU-driven packet includes this offscreen draw.
    scene.instanceRuns = true;
    scene.updateWorld();
    return scene;
}

template <class Error, class F> void reject(F operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

const render::FramePacket<>& prepare(render::Renderer<>& renderer, unsigned width, unsigned height,
                                     bool gpuDriven = false) {
    const auto& packet = renderer.prepare({
        .camera = {{0, 0, 3}, {0, 0, -1}, 0, float(width) / float(height), .1f, 10, {0, 1, 0}, 2},
        .width = width,
        .height = height,
        .gpuDriven = gpuDriven,
    });
    std::vector<unsigned> expected{0, 1, 2};
    if (gpuDriven)
        expected.push_back(4);
    if (packet.gpuDriven != gpuDriven || packet.opaque != expected ||
        packet.transparent != std::vector<unsigned>{3})
        throw std::runtime_error("Unexpected forward draw order or culling mode");
    return packet;
}

void checkHud(gpu::Device& device, render::Renderer<>& renderer, const fs::path& output) {
    const gpu::RenderTarget feed{192, 128};
    device.setTargets({&feed, 1});
    gpu::Hud hud;
    hud.target(0, {16, 32, 192, 128});
    hud.rect({224, 32, 128, 128}, {.2f, .4f, .6f, 1});
    hud.sprite(1, {240, 48, 96, 96});
    reject<std::logic_error>([&] { device.present(hud); }, "Accepted a target with no picture");
    device.renderTo(0, prepare(renderer, feed.width, feed.height));
    gpu::Hud invalid;
    invalid.target(1, {0, 0, 64, 64});
    reject<std::invalid_argument>([&] { device.present(invalid); }, "Accepted an undeclared target");
    device.present(hud);
    const auto stats = device.displayStats();
    if (stats.views != 1 || stats.quads != 3 || stats.batches != 2)
        throw std::runtime_error("Lost a recorded view or HUD batch after rejection");
    device.capture(output / "hud.png");
    device.setTargets({&feed, 1});
    device.present(hud);
    if (device.displayStats().views)
        throw std::runtime_error("Reusing a feed counted another view");
    device.capture(output / "hud-retained.png");
}

void check(gpu::Config config, const fs::path& output) {
    auto scene = cards();
    render::Renderer<> renderer{scene};
    config.gpuCulling = true;
    gpu::Device device(scene, config);
    std::printf("Adapter %s\n", device.adapter().c_str());
    const auto& original = prepare(renderer, 384, 256);
    device.render(original);
    device.capture(output / "forward.png");
    reject<std::invalid_argument>([&] { device.resize(0, 256); }, "Accepted zero width");
    device.capture(output / "rejected.png");
    device.resize(301, 221);
    reject<std::invalid_argument>([&] { device.render(original); }, "Accepted a frame at the old size");
    reject<std::logic_error>([&] { device.capture(output / "stale.png"); }, "Captured a stale frame");
    device.render(prepare(renderer, 301, 221));
    device.capture(output / "resized.png");
    device.resize(384, 256);
    // The device copied the run policy along with its mesh. The back cards
    // must still share a command when the caller edits the source scene.
    scene.instanceRuns = false;
    device.render(prepare(renderer, 384, 256, true));
    device.capture(output / "culled.png");
    scene.instanceRuns = true;
    device.render(prepare(renderer, 384, 256));
    device.capture(output / "restored.png");
    checkHud(device, renderer, output);

#ifdef ENGINE_MATERIAL_MAPS
    config.gpuCulling = false;
    config.materialMaps = true;
    gpu::Device maps(scene, config);
    const auto& packet = prepare(renderer, 384, 256);
    const render::Texture green{"green", 1, 1, 1, render::Format::srgb8, {0, 255, 0, 255}};
    const gpu::MaterialMap change{1, gpu::Channel::albedo, &green};
    maps.setMaterialMaps({&change, 1});
    maps.render(packet);
    maps.capture(output / "maps.png");
    const gpu::MaterialMap wrong{1, gpu::Channel::orm, &green};
    reject<std::invalid_argument>([&] { maps.setMaterialMaps({&wrong, 1}); }, "Accepted sRGB ORM");
    maps.render(packet);
    maps.capture(output / "maps-rejected.png");
    maps.setMaterialMaps({});
    maps.render(packet);
    maps.capture(output / "maps-restored.png");
#endif
}
} // namespace

int main(int argc, char** argv) try {
    auto config = engine::gpu::test::captureConfig(argc, argv);
    check(config, argv[2]);
#ifdef ENGINE_VULKAN
    const auto cache = engine::gpu::vk::cache::stats();
    if (cache != engine::gpu::vk::cache::Stats{})
        std::printf("Vulkan caches %" PRIu64 " loaded %" PRIu64 " pipelines %" PRIu64 " stores %" PRIu64
                    " rejected %" PRIu64 " skipped %" PRIu64 " failures %" PRIu64 "\n",
                    cache.created, cache.loaded, cache.pipelines, cache.stores, cache.rejected, cache.skipped,
                    cache.failures);
#endif
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Forward capture failed. %s\n", error.what());
    return 1;
}
