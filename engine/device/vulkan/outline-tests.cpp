// SPDX-License-Identifier: MIT
// A slanted white card is half hidden behind a black occluder. Its outline
// uses the highest style number to exercise both stencil and colour lookup.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

struct Selected : render::ScenePolicy {
    bool enabled = true;
    void configure(unsigned id, const render::Material&, render::DrawStyle& style) const {
        if (enabled && id == 0)
            style.outline = gpu::maxOutlines;
    }
};

void check(const gpu::Config& config, const fs::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "marked", .base = glm::vec4(1), .unlit = true},
                       {.name = "occluder", .base = {0, 0, 0, 1}, .unlit = true}};
    auto& card = scene.nodes[0].local;
    card[0][0] = card[1][1] = .75f;
    card[1][0] = .140625f;
    auto& cover = scene.nodes[1].local;
    cover = glm::mat4(1);
    cover[0][0] = .6f;
    cover[1][1] = 1.1f;
    cover[3] = {-.6f, 0, .65f, 1};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128, .photometric = true, .outlineSamples = samples});
    std::printf("%u-sample outlines on %s\n", samples, pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {0, 0, 0, 1}};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    Selected selected;
    const auto draw = [&](const char* name, unsigned count, bool clipped = false) {
        pipeline.draw(view, light, effects, selected);
        const auto state = pipeline.outlineState();
        const auto box = state.area;
        if (state.draws != count || state.samples != samples || (!count && box != glm::uvec4(0)) ||
            (count && (!box.z || !box.w || box.z > 180 || box.w > 160 || box.x + box.z > view.width ||
                       box.y + box.w > view.height || (box.x + box.z == view.width) != clipped)))
            throw std::runtime_error(std::string("Unexpected outline count, samples or bounds in ") + name);
        pipeline.capture(output / ("outline-" + std::to_string(samples) + "-" + name + ".png"));
    };
    draw("off", 0);
    auto& style = effects.outlines.back();
    style = {.line = {1, 1, 0, 1},
             .hiddenLine = {1, 0, 1, 1},
             .fill = {0, 1, 0, .5f},
             .hiddenFill = {1, 0, 0, .5f},
             .width = 6};
    draw("on", 1);
    const auto margin = effects.outlineMargin;
    effects.outlineMargin = .8f;
    draw("margin", 1);
    effects.outlineMargin = margin;
    style.width = .25f;
    try {
        pipeline.draw(view, light, effects, selected);
        throw std::runtime_error("Accepted a subminimum outline width");
    } catch (const std::invalid_argument&) {
        style.width = 6;
    }
    draw("recovered", 1);
    card[3].x = 2.0625f;
    scene.updateWorld();
    draw("clipped", 1, true);
    card[3].x = 0;
    scene.updateWorld();
    selected.enabled = false;
    draw("unmarked", 0);
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = engine::gpu::test::captureConfig(argc, argv);
    for (const auto samples : {1u, 4u})
        check(config, argv[2], samples);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Outlines: %s\n", e.what());
    return 1;
}
