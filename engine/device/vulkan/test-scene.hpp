// SPDX-License-Identifier: MIT
#pragma once
#include "../pipeline.hpp"
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace engine::gpu::test {
inline Config captureConfig(int argc, char** argv) {
    const bool software = argc == 4 && std::string_view(argv[3]) == "--software";
    if (argc != 3 && !software)
        throw std::invalid_argument(
            "Supply the staged shader directory, an output directory and optionally --software");
    std::filesystem::create_directories(argv[2]);
    return {.width = 384, .height = 256, .shaderDirectory = argv[1], .softwareAdapter = software, .repeatable = true};
}

inline render::Scene receiverAndBlocker() {
    render::Scene scene;
    scene.vertices = {
        {{-1, -1, 0}, {0, 0, 1}, {0, 1}, {1, 0, 0, 1}, glm::vec4(1)},
        {{1, -1, 0}, {0, 0, 1}, {1, 1}, {1, 0, 0, 1}, glm::vec4(1)},
        {{1, 1, 0}, {0, 0, 1}, {1, 0}, {1, 0, 0, 1}, glm::vec4(1)},
        {{-1, 1, 0}, {0, 0, 1}, {0, 0}, {1, 0, 0, 1}, glm::vec4(1)},
    };
    scene.indices = {0, 1, 2, 0, 2, 3};
    scene.materials = {
        {.name = "receiver", .base = {.6f, .6f, .6f, 1}},
        {.name = "blocker", .base = {.86f, .07f, .02f, 1}},
    };
    scene.nodes = {{"receiver"}, {"blocker"}};
    scene.draws = {{0, 0, 0, 6, {-1, -1, 0}, {1, 1, 0}}, {1, 1, 0, 6, {-1, -1, 0}, {1, 1, 0}}};
    scene.nodes[0].local[0][0] = 1.9f;
    scene.nodes[0].local[1][1] = 1.18f;
    // The slanted silhouette gives the 4x resolve a measurable coverage change.
    scene.nodes[1].local[0] = {.24f, .07f, 0, 0};
    scene.nodes[1].local[1] = {-.105f, .36f, 0, 0};
    scene.nodes[1].local[3] = {.4f, .1f, .65f, 1};
    scene.updateWorld();
    return scene;
}

inline render::ViewInput camera(const Config& config) {
    return {
        .camera = {{0, 0, 3}, {0, 0, -1}, 2 * std::atan(.5f), 1.5f, .1f, 10},
        .width = config.width,
        .height = config.height,
    };
}
} // namespace engine::gpu::test
