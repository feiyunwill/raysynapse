// SPDX-License-Identifier: MIT
// The first square has baked vertices. The second uses a per-draw value
// over the neutral tail. A live white lamp tests the fourth shadow channel.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

struct Places : render::ScenePolicy {
    render::BakedLight right{};
    void configure(unsigned id, const render::Material&, render::DrawStyle& style) const {
        if (id == 1)
            style.baked = right;
    }
};

void check(const gpu::Config& config, const fs::path& output) {
    auto scene = gpu::test::receiverAndBlocker();
    const auto square = scene.vertices;
    scene.vertices.insert(scene.vertices.end(), square.begin(), square.end());
    scene.indices.insert(scene.indices.end(), {4, 5, 6, 4, 6, 7});
    scene.draws[1].firstIndex = 6;
    for (unsigned i = 0; i < 2; ++i) {
        scene.materials[i].base = glm::vec4(1);
        auto& transform = scene.nodes[i].local;
        transform = glm::mat4(1);
        transform[0][0] = transform[1][1] = .5625f;
        transform[3].x = i ? 1.125f : -1.125f;
    }
    scene.updateWorld();
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(.25f), .radiance = glm::vec3(0)};
    const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    Places places;
    const auto draw = [&](gpu::Pipeline& pipeline, const char* name) {
        pipeline.draw(view, light, effects, places);
        pipeline.capture(output / (std::string("baked-") + name + ".png"));
    };
    const glm::vec4 shade{1, 1, 1, 0};
    {
        gpu::Pipeline ordinary(scene, config, {.shadowResolution = 128, .photometric = true});
        draw(ordinary, "off");
    }
    scene.baked.assign(4, render::bakeLight(glm::vec3(0), 0, shade));
    gpu::Pipeline pipeline(scene, config, {.shadowResolution = 128, .photometric = true, .bakedLight = true});
    std::printf("Baked light on %s\n", pipeline.adapter().c_str());
    draw(pipeline, "sky");

    const render::SceneEdit::Range left{0, 4};
    const auto edit = [&] {
        const auto upload = pipeline.edit({.vertices = {&left, 1}});
        if (upload.grew || upload.uploaded != 4 * (sizeof(render::Vertex) + sizeof(render::BakedLight)))
            throw std::runtime_error("Expected four vertices and their baked light to upload in place");
    };
    scene.baked[0] = scene.baked[3] = render::bakeLight({1, 0, 0}, 0, shade);
    scene.baked[1] = scene.baked[2] = render::bakeLight({0, 0, 1}, 0, shade);
    edit();
    draw(pipeline, "vertices");
    places.right = render::bakeLight({0, 1, 0}, 0, shade);
    draw(pipeline, "draw");
    render::lights::Light lamp{
        .position = {0, 0, 1.5f}, .range = 6, .intensity = glm::vec3(18), .bakedLamp = 3};
    pipeline.setLights({&lamp, 1});
    draw(pipeline, "blocked");
    places.right = render::bakeLight({0, 1, 0}, 0);
    draw(pipeline, "right");
    lamp.bakedLamp = -1;
    pipeline.setLights({&lamp, 1});
    draw(pipeline, "open");
    scene.baked[1].sky = 2;
    try {
        edit();
        throw std::runtime_error("Accepted invalid baked sky visibility");
    } catch (const std::invalid_argument&) {
        scene.baked[1].sky = 0;
    }
    draw(pipeline, "rejected");
    pipeline.setLights({});
    places.right = {};
    scene.baked.clear();
    edit();
    draw(pipeline, "neutral");
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = engine::gpu::test::captureConfig(argc, argv);
    check(config, argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Baked light: %s\n", e.what());
    return 1;
}
