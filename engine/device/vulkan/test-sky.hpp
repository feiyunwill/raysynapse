// SPDX-License-Identifier: MIT
#pragma once
#include "test-scene.hpp"
#include <cstdio>

namespace engine::gpu::test {
// A new sky runs three scattering turns, then two more a row at a time.
// The first request for clouds can also start asynchronous program creation.
// Finish the clear-air rows before that request so the compiler's completion
// time cannot change the light in a fixed-frame comparison. Keep the original
// first clear frame and the later transition to clouds as separate controls.
inline void settleClearAir(Pipeline& pipeline, render::ViewInput view, const Lighting& light,
                           const Effects& effects) {
    const auto& sky = effects.openSky;
    if (!sky.enabled() || sky.clouds.any() || sky.highClouds.any() || effects.weather.precipitation > 0)
        throw std::runtime_error("Clear air needs an active sky without clouds or precipitation");
    const auto bytes = pipeline.openSkyState().bytes;
    const auto weather = pipeline.weatherState().bytes;
    constexpr unsigned turns = 2 * detail::skyAgainParts;
    view.cut = true; // Freeze the camera clock and keep temporal history cold.
    for (unsigned i = 0; i < turns; ++i) {
        FrameStats::Totals stats{};
        pipeline.draw(view, light, effects, render::ScenePolicy{}, nullptr, &stats);
        const auto& state = pipeline.openSkyState();
        const auto& up = pipeline.upscaleState();
        if (!stats.views || state.tier != sky.tier || !state.reason.empty() || state.cloudsComing ||
            state.bytes != bytes || pipeline.weatherState().bytes != weather ||
            pipeline.weatherState().drops || up.preparing ||
            (up.active == UpscaleActive::fsr31 && (!up.reset || up.historyFrames != 1)))
            throw std::runtime_error("Clear-air warmup changed sky storage, weather or view history");
    }
    std::printf("Settled clear air over %u fixed draws before requesting clouds\n", turns);
}
} // namespace engine::gpu::test
