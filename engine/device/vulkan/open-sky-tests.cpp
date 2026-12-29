// SPDX-License-Identifier: MIT
// A lit foreground occludes the lower sky. Widths around 256 exercise the
// switch from the shared panorama to a cloud history owned by this camera.
#include "test-sky.hpp"
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace fs = std::filesystem;
using Tier = render::SkyTier;

void check(const gpu::Config& config, const fs::path& output, unsigned samples, bool clearOnly) {
    auto scene = gpu::test::receiverAndBlocker();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .reversedDepth = samples == 4,
                            .virtualGeometry = 0,
                            .occlusionCulling = false,
                            .openSky = true,
                            .outputPass = true});
    auto view = gpu::test::camera(config);
    view.camera.forward = glm::normalize(glm::vec3(0, .4f, -1));
    const auto fixed = view;
    const auto prefix = (clearOnly ? "clear-sky-" : "open-sky-") + std::to_string(samples) + "-";
    const gpu::Lighting light{.clear = {0, 0, 0, 1}, .ambient = glm::vec3(.02f), .radiance = glm::vec3(0)};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    auto& sky = effects.openSky;
    const auto capture = [&](const char* name) { pipeline.capture(output / (prefix + name + ".png")); };
    const auto draw = [&](const char* name, bool cut = true) {
        view.cut = cut;
        const auto start = std::chrono::steady_clock::now();
        unsigned pending = 0;
        for (;;) {
            pipeline.draw(view, light, effects);
            const auto& state = pipeline.openSkyState();
            if (state.asked != sky.tier || state.tier != sky.tier || !state.reason.empty() ||
                (sky.enabled() &&
                 (!state.bytes || !std::isfinite(state.lightAge) || !(state.light.radiance.g > 0) ||
                  glm::dot(state.light.direction, glm::normalize(sky.sun)) < .99f)))
                throw std::runtime_error(prefix + name + " wrong sky state " + state.reason);
            if (!state.cloudsComing)
                break;
            ++pending;
            // D3D12 creates cloud pipelines asynchronously. Keep the shot
            // and its clock fixed until their first completed sky.
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(90))
                throw std::runtime_error(prefix + name + " cloud programs not ready");
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        if (pending)
            std::printf("%s%s drew %u views while preparing clouds\n", prefix.c_str(), name, pending);
        capture(name);
    };
    std::printf("%s on %s\n", prefix.c_str(), pipeline.adapter().c_str());
    draw("off");
    const render::OpenSky day{.tier = Tier::low, .sun = {.6f, .8f, .5f}, .stars = 0};
    sky = day;
    draw("day");
    const auto clearBytes = pipeline.openSkyState().bytes;
    sky.sunlight = -1;
    try {
        pipeline.draw(view, light, effects);
        throw std::runtime_error("Negative sunlight accepted");
    } catch (const std::invalid_argument&) {
        capture("rejected");
    }
    sky = day;
    sky.sun = {.8f, .065f, .4f};
    draw("sunset");
    sky = day;
    draw("noon");
    if (!clearOnly) {
        gpu::test::settleClearAir(pipeline, view, light, effects);
        sky.clouds = {.cover = .8f, .heaps = .45f, .height = 1200, .thickness = 1100};
        draw("clouds");
        const auto cloudBytes = pipeline.openSkyState().bytes;
        if (cloudBytes <= clearBytes)
            throw std::runtime_error("No additional storage for cloud simulation");
        std::printf("Sky bytes %llu clear, %llu with clouds\n", static_cast<unsigned long long>(clearBytes),
                    static_cast<unsigned long long>(cloudBytes));
        draw("held", false);
        view.camera.forward = glm::normalize(glm::vec3(.28f, .4f, -1));
        sky.time += .0625;
        sky.driftX += .5;
        draw("turn", false);
        view = fixed;
        draw("cut");
        for (const auto width : {255u, 256u, 257u}) {
            view.width = width;
            view.height = width == 256 ? 128u : 173u;
            view.camera.aspect = float(width) / float(view.height);
            pipeline.resize(view.width, view.height);
            draw(width == 255 ? "small" : width == 256 ? "boundary" : "odd");
        }
        view = fixed;
        pipeline.resize(view.width, view.height);
        sky = day;
        sky.highClouds = {.cirrus = .6f, .veil = .45f};
        draw("high");
        sky = day;
        draw("clear");
    }
    sky = {};
    draw("disabled");
}
} // namespace

int main(int argc, char** argv) try {
    const bool clearOnly = argc > 3 && std::string_view(argv[argc - 1]) == "--clear-only";
    const auto config = gpu::test::captureConfig(argc - int(clearOnly), argv);
    for (const auto samples : {1u, 4u})
        check(config, argv[2], samples, clearOnly);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Open sky test failed. %s\n", e.what());
    return 1;
}
