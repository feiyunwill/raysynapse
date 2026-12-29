// SPDX-License-Identifier: MIT
// A two-triangle wall covers one of two banks of squares. Both banks
// share one 512-triangle mesh. Alternating copies span three mask words.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;
constexpr unsigned side = 16, triangles = 2 * side * side;
constexpr float unit = 3.f / 128, nearUnit = 2.4f / 128;

struct Colours : render::ScenePolicy {
    void configure(unsigned id, const render::Material&, render::DrawStyle& style) const {
        if (id)
            style.base = id % 2 ? glm::vec4(0, 1, 0, 1) : glm::vec4(0, 0, 1, 1);
    }
};

render::Scene banks() {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "wall", .base = {1, 0, 0, 1}, .unlit = true},
                       {.name = "tile", .unlit = true}};
    scene.nodes.resize(1);
    scene.draws.resize(1);
    auto& wall = scene.nodes.front().local;
    wall[0][0] = 28 * nearUnit;
    wall[1][1] = 47 * nearUnit;
    wall[3] = {-42 * nearUnit, 0, .6f, 1};
    const unsigned start = unsigned(scene.vertices.size()), first = unsigned(scene.indices.size());
    for (unsigned y = 0; y <= side; ++y) {
        for (unsigned x = 0; x <= side; ++x) {
            const glm::vec2 uv{float(x) / side, float(y) / side};
            scene.vertices.push_back(
                {{2 * uv.x - 1, 2 * uv.y - 1, 0}, {0, 0, 1}, uv, {1, 0, 0, 1}, glm::vec4(1)});
            if (x != side && y != side) {
                const auto a = start + y * (side + 1) + x, b = a + side + 1;
                scene.indices.insert(scene.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        }
    }
    for (unsigned i = 0; i < 64; ++i) {
        const auto tile = i / 2;
        const float x = float((i % 2 ? 126 : 42) + (tile % 4) * 8);
        const float y = float(29 + (tile / 4) * 10);
        glm::mat4 transform(1);
        transform[0][0] = transform[1][1] = 3 * unit;
        transform[3] = {(x - 96) * unit, (64 - y) * unit, 0, 1};
        scene.nodes.push_back({"tile", -1, transform});
        scene.draws.push_back({i + 1, 1, first, 3 * triangles, {-1, -1, 0}, {1, 1, 0}});
    }
    scene.updateWorld();
    return scene;
}

void check(const gpu::Config& config, const fs::path& output, unsigned samples, bool enabled) {
    auto scene = banks();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .reversedDepth = samples == 4,
                            .shadowPages = 1,
                            .pageSize = 256,
                            .virtualGeometry = 0,
                            .occlusionCulling = enabled,
                            .sunCache = false});
    pipeline.setSunCascades(1, 5);
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}};
    const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    const std::string profile = "hidden-" + std::to_string(samples) + (enabled ? "-on-" : "-off-");
    const auto draw = [&](const char* name) {
        pipeline.draw(view, light, effects, Colours{});
        if (name)
            pipeline.capture(output / (profile + name + ".png"));
    };
    draw("cold");
    // Let each backend collect an earlier submission before reading counts.
    for (unsigned i = 0; i < 4; ++i)
        draw(nullptr);
    draw("warm");
    const auto state = pipeline.occlusionCulling();
    std::printf("%s on %s: %u tested, %u hidden, %u triangles, %llu bytes, %s\n", profile.c_str(),
                pipeline.adapter().c_str(), state.tested, state.hidden, state.triangles,
                static_cast<unsigned long long>(state.bytes), state.reason.c_str());
    if (enabled) {
        if (state.technique != gpu::CullingTechnique::occlusion || !state.reason.empty() || !state.bytes ||
            state.tested != 64 || state.hidden != 32 || state.triangles != 32 * triangles)
            throw std::runtime_error("Expected 32 of 64 tiles hidden by the left wall");
    } else if (state.technique != gpu::CullingTechnique::view || state.reason.empty() || state.tested ||
               state.hidden || state.triangles)
        throw std::runtime_error("Expected view-only visibility with culling disabled");
    // The second round must draw the previously hidden tiles immediately.
    auto& wall = scene.nodes[0];
    wall.local[3].x = 42 * nearUnit;
    scene.updateWorld();
    draw("move");
    draw("hold");
    wall.visible = false;
    scene.updateWorld();
    draw("clear");
    wall.visible = true;
    wall.local[3].x = -42 * nearUnit;
    scene.updateWorld();
    draw("restored");
}
} // namespace

int main(int argc, char** argv) try {
    auto config = engine::gpu::test::captureConfig(argc, argv);
    config.width = 192;
    config.height = 128;
    for (const auto samples : {1u, 4u})
        for (const auto enabled : {false, true})
            check(config, argv[2], samples, enabled);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Occlusion culling: %s\n", e.what());
    return 1;
}
