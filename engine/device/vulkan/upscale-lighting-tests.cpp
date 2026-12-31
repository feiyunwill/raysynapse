// SPDX-License-Identifier: MIT
// With FSR the scene attachments are larger than their populated viewport.
// Match fog attenuation, camera-only sun blockers and automatic point lighting.
#include "test-scene.hpp"
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace fs = std::filesystem;

// Keep the sun map clear for contact checks. Other controls use the ordinary
// caster policy, so the emitter behind the camera-facing card still bounces.
struct CameraOnly : render::ScenePolicy {
    void configure(unsigned, const render::Material&, render::DrawStyle& style) const {
        style.castsShadow = false;
    }
};

void check(const gpu::Config& config, const fs::path& output, bool reverse) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials[1].base = {0, 0, 0, 1};
    scene.materials[1].doubleSided = true;
    scene.materials.push_back({.name = "panel", .emissive = {7, 1, 0}});
    glm::mat4 panel(1);
    panel[0][0] = -.55f;
    panel[1][1] = .65f;
    panel[2][2] = -1;
    panel[3] = {-.82f, 0, 1.1f, 1};
    scene.nodes.push_back({"panel", -1, panel});
    scene.draws.push_back({2, 2, 0, 6, {-1, -1, 0}, {1, 1, 0}});
    auto& block = scene.nodes[1].local;
    block = glm::mat4(1);
    block[0][0] = .26f;
    block[1][1] = .42f;
    block[3] = {.12f, .12f, .2f, 1};
    scene.updateWorld();
    constexpr gpu::Upscale request{gpu::UpscaleMode::quality, gpu::UpscaleTechnique::fsr};
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .photometric = true,
                            .reversedDepth = reverse,
                            .shadowPages = 1,
                            .pageSize = 256,
                            .virtualGeometry = 0,
                            .occlusionCulling = false,
                            .ambientOcclusion = true,
                            .contactShadows = true,
                            .fogTile = 8,
                            .fogSlices = 48,
                            .sunCache = false,
                            .diffuseGrid = true,
                            .diffuseDraws = 8,
                            .upscale = request});
    pipeline.setSunCascades(1, 5);
    const std::string prefix = reverse ? "upscale-lighting-reverse-" : "upscale-lighting-forward-";
    std::printf("%s on %s\n", prefix.c_str(), pipeline.adapter().c_str());
    auto view = gpu::test::camera(config);
    view.sampling = render::Sampling::temporal;
    gpu::Lighting light{.clear = {0, 0, 0, 1},
                        .ambient = glm::vec3(1),
                        .direction = {1, .15f, .65f},
                        .radiance = glm::vec3(0)};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    unsigned tick = 0;
    const auto draw = [&](const char* name, gpu::LightPointState expected = {}, bool traced = false) {
        view.time = float(++tick) / 60;
        view.cut = true;
#ifdef __EMSCRIPTEN__
        constexpr bool slow = true; // A browser without a cache compiles the programs for longer than five seconds.
#else
        const bool slow = config.softwareAdapter;
#endif
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(slow ? 45 : 5);
        for (;;) {
            gpu::FrameStats::Totals stats{};
            if (effects.shadows)
                pipeline.draw(view, light, effects, CameraOnly{}, nullptr, &stats);
            else
                pipeline.draw(view, light, effects, render::ScenePolicy{}, nullptr, &stats);
            const auto state = pipeline.upscaleState();
            if (!state.preparing && stats.views) {
                if (state.heldLastPicture || state.active != gpu::UpscaleActive::fsr31 ||
                    state.requested != request || state.reason != gpu::UpscaleReason::none ||
                    state.width != 2 * view.width / 3 || state.height != 2 * view.height / 3 ||
                    state.outputWidth != view.width || state.outputHeight != view.height ||
                    state.historyFrames != 1 || !state.reset || !state.gpuBytes)
                    throw std::runtime_error(prefix + name + " did not render with FSR 3.1");
                if (effects.indirect == 0 && expected.occlusion &&
                    pipeline.diffuseBytes() != gpu::detail::pointLayout(state.width, state.height).bytes())
                    throw std::runtime_error(prefix + name +
                                             " did not size light points to the render viewport");
                break;
            }
            if (!state.preparing || std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error(prefix + name + " could not finish preparation. " + state.detail);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        const auto technique =
            effects.indirect > 0 ? gpu::DiffuseTechnique::probes : gpu::DiffuseTechnique::off;
        if (pipeline.lightPoints() != expected || pipeline.occlusionTraced() != traced ||
            pipeline.contactShadows() != effects.contactShadows.enabled || pipeline.contactLamps() ||
            pipeline.diffuseLight() != technique || pipeline.diffuseLimited())
            throw std::runtime_error(prefix + name + " selected unexpected lighting");
        pipeline.capture(output / (prefix + name + ".png"));
    };
    draw("clear");
    effects.fog = {.extinction = .64f, .albedo = glm::vec3(0), .distance = 6};
    draw("fog");
    effects.fog = {};
    draw("restored");
    effects.ambientOcclusion = {.enabled = true, .radius = .6f, .quality = gpu::OcclusionQuality::high};
    draw("ambient", {.occlusion = true});
    effects.ambientOcclusion.enabled = false;
    light.ambient = glm::vec3(.08f);
    light.radiance = glm::vec3(4);
    effects.shadows = true;
    draw("sun");
    effects.contactShadows = {.enabled = true, .thickness = .015f, .lamps = 0};
    draw("contact");
    effects.ambientOcclusion.enabled = true;
    draw("combined", {.occlusion = true});
    effects.shadows = false;
    effects.contactShadows.enabled = effects.ambientOcclusion.enabled = false;
    light.ambient = light.radiance = glm::vec3(0);
    block[3].x = .58f;
    scene.updateWorld();
    draw("dark");
    effects.indirect = 1;
    effects.diffuseLight = gpu::DiffuseLight::probes;
    draw("probes", {.probes = true});
    effects.ambientOcclusion.enabled = true;
    draw("both", {.probes = true, .occlusion = true});
    effects.lightPoints = gpu::LightPoints::everyPixel;
    draw("pixel");
    effects.lightPoints = gpu::LightPoints::automatic;
    effects.ambientOcclusion.quality = gpu::OcclusionQuality::traced;
    draw("trace", {.probes = true}, true);
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    for (bool reverse : {false, true})
        check(config, argv[2], reverse);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Upscaling lighting failed. %s\n", e.what());
    return 1;
}
