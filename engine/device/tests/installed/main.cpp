// SPDX-License-Identifier: MIT
#include <engine/device/device.hpp>
#include <engine/device/pipeline.hpp>
#include <utility>

namespace {
struct Refused {};

struct Selection final : engine::render::ScenePolicy {
    Selection() = default;
    Selection(const Selection&) = delete;
    Selection(Selection&&) = default;

    bool refuse = false;
    unsigned calls = 0;
    void begin(const engine::render::FrameView&, const engine::render::Frustum&) {
        ++calls;
        if (std::exchange(refuse, false))
            throw Refused{};
    }
};

void drawViews(engine::gpu::Pipeline& pipeline, engine::render::ViewInput input) {
    Selection policy;
    pipeline.renderTo(0, input, {}, {}, policy);
    pipeline.draw(input, {}, {}, std::move(policy));
}
} // namespace

int main() {
    // Keep both policy instantiations in the link without opening a device.
    auto* volatile entry = &drawViews;
    if (!entry)
        return 1;
    engine::gpu::validateLighting({});
    engine::render::Scene scene;
    if (engine::gpu::prepareSceneTextures(scene, {}) != 0)
        return 1;

    // Exercise the same policy with the scene renderer on the CPU.
    engine::render::Renderer<1> renderer(scene);
    const engine::render::ViewInput input{{{0, 0, 3}, {0, 0, -1}, 1, 1, .1f, 10}, 16, 16};
    Selection policy;
    renderer.prepare(input, {}, policy);
    policy.refuse = true;
    try {
        renderer.prepare(input, {}, policy);
        return 1;
    } catch (const Refused&) {
    }
    const auto& retry = renderer.prepare(input, {}, std::move(policy));
    return policy.calls != 3 || !retry.view.reset;
}
