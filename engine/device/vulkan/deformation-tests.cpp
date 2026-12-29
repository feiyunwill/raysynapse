// SPDX-License-Identifier: MIT
// Bend and weighted skinning must place the same four vertices at the same
// coordinates as a CPU reference, leaving a separate static mesh untouched.
#include "test-scene.hpp"
#include "../../render/bend.hpp"
#include "../../render/skinning.hpp"
#include <array>
#include <cstdio>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

render::Scene cards() {
    auto scene = gpu::test::receiverAndBlocker();
    const auto rest = scene.vertices;
    scene.vertices.insert(scene.vertices.end(), rest.begin(), rest.end());
    scene.indices.insert(scene.indices.end(), {4, 5, 6, 4, 6, 7});
    scene.draws[1].firstIndex = 6;
    scene.draws[1].maximum.x = 1.5f;
    scene.materials[0].unlit = scene.materials[1].unlit = true;
    for (unsigned i = 0; i < 2; ++i) {
        auto& world = scene.nodes[i].local;
        world = glm::mat4(glm::mat3(i ? .75f : .45f));
        world[3].x = i ? .45f : -1.05f;
    }
    scene.updateWorld();
    return scene;
}

void check(const gpu::Config& config, const fs::path& output) {
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}};
    const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    const auto draw = [&](gpu::Pipeline& pipeline, const char* name, const render::Bend* pose = nullptr) {
        pipeline.draw(view, light, effects, render::ScenePolicy{}, pose);
        pipeline.capture(output / (std::string("deform-") + name + ".png"));
    };
    // Both endpoints reach full deflection. Only the bottom edge shifts
    // right, by half a local unit. The reference does no GPU deformation.
    const render::Bend rest{.pivotScale = {0, 0, 0, .75f}, .reach = {2, -2, 0, 0}};
    auto shifted = rest;
    shifted.bottom.y = .5f;
    {
        auto reference = cards();
        for (auto& vertex : std::span(reference.vertices).subspan(4))
            vertex.position = shifted.point(vertex.position);
        gpu::Pipeline pipeline(reference, config, {.shadowResolution = 128, .photometric = true});
        draw(pipeline, "reference");
    }
    auto scene = cards();
    scene.deform.firstVertex = 4;
    scene.deform.firstDraw = 1;
    {
        gpu::Pipeline pipeline(scene, config,
                               {.shadowResolution = 128, .computeBend = true, .photometric = true});
        std::printf("Compute bend on %s\n", pipeline.adapter().c_str());
        draw(pipeline, "bend-rest", &rest);
        try {
            pipeline.draw(view, light, effects);
            throw std::runtime_error("Accepted a missing bend field");
        } catch (const std::invalid_argument&) {
        }
        draw(pipeline, "bend-moved", &shifted);
        draw(pipeline, "bend-reset", &rest);
    }
    {
        std::array<render::SkinWeights, 4> weights{};
        for (unsigned i = 0; i < weights.size(); ++i) {
            weights[i].joints[1] = 1;
            weights[i].weights[0] = i < 2 ? .5f : 1.f;
            weights[i].weights[1] = i < 2 ? .5f : 0.f;
        }
        const render::SkinActor actor{std::span(scene.vertices).subspan(4), weights, 2, 4};
        render::Skinning setup(scene, std::span(&actor, 1), render::Skinning::Rest::scene);
        std::array pose{glm::mat4(1), glm::mat4(1)};
        if (!setup.setPalette(0, pose))
            throw std::runtime_error("Could not initialise joint palette");
        gpu::Pipeline pipeline(scene, config,
                               {.shadowResolution = 128, .photometric = true, .skinning = &setup});
        std::printf("Compute skinning on %s\n", pipeline.adapter().c_str());
        draw(pipeline, "skin-rest");
        pose[1][3].x = 1;
        if (!setup.setPalette(0, pose) || setup.setPalette(0, std::span(pose).first(1)))
            throw std::runtime_error("Failed palette validation");
        draw(pipeline, "skin-moved");
        pose[1][3].x = 0;
        if (!setup.setPalette(0, pose) || !setup.restart(0))
            throw std::runtime_error("Could not restart skinned actor");
        draw(pipeline, "skin-reset");
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        throw std::invalid_argument("Supply the staged shader directory and an output directory");
    std::filesystem::create_directories(argv[2]);
    check({.width = 288, .height = 192, .shaderDirectory = argv[1]}, argv[2]);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Deformation test failed. %s\n", error.what());
    return 1;
}
