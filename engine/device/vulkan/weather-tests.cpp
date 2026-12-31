// SPDX-License-Identifier: MIT
// A roof shelters one half of a matte floor without casting a sun shadow.
// A fixed precipitation clock lets a cut repeat the same streaks.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

void check(const gpu::Config& config, const fs::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "floor", .base = {.23f, .23f, .23f, 1}, .roughness = .78f},
                       {.name = "roof", .base = {.1f, .04f, .015f, 1}, .doubleSided = true}};
    auto& roof = scene.nodes[1].local;
    scene.nodes[0].local = glm::mat4({6, 0, 0, 0}, {0, 0, -4, 0}, {0, 1, 0, 0}, {0, -1, -2, 1});
    roof = glm::mat4({2.5f, 0, 0, 0}, {0, 0, -3, 0}, {0, 1, 0, 0}, {-2.5f, 2, -1, 1});
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .reversedDepth = samples == 4,
                            .shadowPages = samples == 4 ? 1u : 0u,
                            .pageSize = 256,
                            .virtualGeometry = 0,
                            .occlusionCulling = false,
                            .weather = true,
                            .outputPass = true,
                            .sunCache = false});
    if (samples == 4)
        pipeline.setSunCascades(1, 8);
    auto view = gpu::test::camera(config);
    const gpu::Lighting light{.clear = {.003f, .01f, .026f, 1},
                              .ambient = glm::vec3(.25f),
                              .direction = {.45f, 1, .2f},
                              .radiance = glm::vec3(2)};
    gpu::Effects effects{.extent = 8, .indirect = 0, .reflections = 0, .shadows = false};
    const auto prefix = "weather-" + std::to_string(samples) + "-";
    const auto capture = [&](const char* name) { pipeline.capture(output / (prefix + name + ".png")); };
    const auto draw = [&](const char* name) {
        scene.updateWorld();
        pipeline.draw(view, light, effects);
        const auto& state = pipeline.weatherState();
        const bool falls = effects.weather.precipitation > 0;
        const bool drops = falls && effects.weatherLook.detail > 0 && !view.camera.orthographic();
        if (state.sheltered != (drops || effects.groundWater.any()) || (state.drops > 0) != drops ||
            state.reason.empty() != (!falls || drops) || (state.sheltered && !state.bytes) ||
            (falls && (effects.weather.temperature < 0 ? state.numbers.snow <= 0 : state.numbers.rain <= 0)))
            throw std::runtime_error("Incorrect weather state for " + prefix + name + " " + state.reason);
        capture(name);
    };
    std::printf("Weather %ux on %s\n", samples, pipeline.adapter().c_str());
    draw("dry");
    effects.groundWater.wetness = 1;
    draw("wet");
    effects.weather.temperature = -5;
    effects.groundWater = {.snowWater = 20};
    draw("covered");
    // The shelter map intentionally omits moving roofs until they have
    // stopped for six successive observations, made every eighth view.
    const auto settle = [&](float x, const char* name) {
        roof[3].x = x;
        scene.updateWorld();
        using Plan = gpu::detail::ShelterPlan;
        for (unsigned i = 0; i < Plan::every * (Plan::settle + 1); ++i)
            pipeline.draw(view, light, effects);
        draw(name);
    };
    settle(2.5f, "moved");
    settle(-2.5f, "restored");
    effects.groundWater = {};
    effects.weather = {.fog = .16f, .fogTop = 8, .fogFalloff = 1};
    draw("mist");
    effects.weather = {.dust = .15f, .dustColor = {1, .4f, .08f}};
    draw("dust");

    effects.weather = {.precipitation = 18, .gustiness = 0, .seconds = 2};
    effects.weatherLook.detail = 0;
    draw("air");
    effects.weatherLook = {.brightness = 2, .detail = .5f};
    view.cut = true;
    draw("rain");
    std::printf("Rain %u drops, %llu bytes\n", pipeline.weatherState().drops,
                static_cast<unsigned long long>(pipeline.weatherState().bytes));
    view.cut = false;
    effects.weather.seconds += .0625;
    draw("tick");
    effects.weatherLook.detail = 2;
    try {
        pipeline.draw(view, light, effects);
        throw std::runtime_error("Invalid weather detail was accepted");
    } catch (const std::invalid_argument&) {
        capture("rejected");
    }
    effects.weatherLook.detail = .5f;
    effects.weather.seconds = 2;
    view.cut = true;
    draw("replay");
    effects.weather = {.temperature = -5, .precipitation = 4, .gustiness = 0, .seconds = 2};
    draw("flakes");
    view.camera.orthoHeight = 4;
    if (samples == 1) {
        draw("parallel");
    } else {
        // A reversed photometric camera cannot be orthographic. Retain the last frame.
        try {
            pipeline.draw(view, light, effects);
            throw std::runtime_error("Reversed orthographic weather was accepted");
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find("orthographic") == std::string_view::npos)
                throw;
            capture("parallel-rejected");
        }
    }
    view = gpu::test::camera(config);
    pipeline.resize(307, 209);
    view.width = 307;
    view.height = 209;
    view.camera.aspect = float(view.width) / float(view.height);
    draw("resized");
    pipeline.resize(config.width, config.height);
    view = gpu::test::camera(config);
    effects.weather = {};
    effects.weatherLook = {};
    draw("clear");
    // Water on the ground alone, without rain.
    effects.groundWater = {.wetness = 1, .puddles = .8f};
    draw("water-on");
    const auto wet = pipeline.weatherState().sheltered;
    effects.groundWater = {};
    draw("water-off");
    const auto dry = pipeline.weatherState().sheltered;
    effects.groundWater = {.wetness = 1, .puddles = .8f};
    draw("water-again");
    if (!wet || dry || !pipeline.weatherState().sheltered)
        throw std::runtime_error("The ground did not turn wet, dry and wet");
    std::printf("State water on %swater-on, off %swater-off, again %swater-again: shelter map read %d, %d, %d\n",
                prefix.c_str(), prefix.c_str(), prefix.c_str(), wet, dry, pipeline.weatherState().sheltered);
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    for (const auto samples : {1u, 4u})
        check(config, argv[2], samples);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Weather test failed. %s\n", e.what());
    return 1;
}
