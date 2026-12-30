// SPDX-License-Identifier: MIT
#pragma once

#include "../light-points.hpp"
#include "../open-sky.hpp"
#include "../picture-layers.hpp"
#include "../ray-shadows.hpp"
#include "../upscaling.hpp"
#include <optional>
#include <utility>

namespace engine::gpu {
enum class ScatterMode;
}

namespace engine::gpu::passes {

// Report recoverable configuration choices through the device's warning channel.
void warn(const char* message);

// The adapter can finish a prefix without producing a picture. Only a picture
// may replace what the public camera queries describe. Fence ownership remains
// with each accepted native submission, including a prefix.
struct Submission {
    struct Pending {
        enum class Source { surface, camera, dlss, fsrRuntime };
        Source source = Source::surface;
        UpscaleReason reason = UpscaleReason::none;
        std::string detail;

        void report(UpscaleState& state) const {
            if (source == Source::surface)
                return;
            state.preparing = source == Source::camera && reason == UpscaleReason::none;
            state.reason = state.preparing ? UpscaleReason::notPrepared : reason;
            state.detail = detail;
            if (source == Source::camera)
                return;
            auto& available = source == Source::dlss ? state.support.dlss : state.support.fsrRuntime;
            available.available = false;
            available.reason = reason;
            available.detail = detail;
        }
    };

    struct Sky {
        std::uint64_t bytes = 0;
        float age = 0;
        bool waiting = false, cloudy = false;
        std::string fault;

        void publish(OpenSkyState& state, unsigned& recent) const {
            const bool enabled = state.asked != render::SkyTier::off;
            state.bytes = bytes;
            state.lightAge = age;
            state.cloudsComing = enabled && waiting;
            recent = enabled && cloudy ? 60 : recent - (recent > 0);
            if (state.cloudsComing && !fault.empty()) {
                state.cloudsComing = false;
                state.reason = "Clouds cannot run here. " + fault;
            }
        }
    };

    struct Picture {
        // Hardware probes and traced surfaces can override the ordinary
        // diffuse selection. An explicit off value is also a real outcome.
        std::optional<DiffuseTechnique> diffuse;
        std::uint64_t diffuseBytes = 0;
        LightPointState points{};
        bool contact = false;
        unsigned lamps = 0;
        RayShadowState rays{};
        ScatterMode scatter{};
        PictureLayer layer = PictureLayer::finished;
        std::optional<unsigned> volumeScale;
        std::uint64_t volumeBytes = 0, weatherBytes = 0;
        Sky sky{};

        [[nodiscard]] DiffuseTechnique technique(bool enabled, bool probes) const noexcept {
            if (!enabled)
                return DiffuseTechnique::off;
            return diffuse.value_or(probes ? DiffuseTechnique::probes : DiffuseTechnique::surface);
        }
    };

    // A material inspection program can finish compiling during this draw.
    // The actual picture is fixed before recording and only the next view
    // may use a program that became available along the way.
    [[nodiscard]] static PictureLayer selectLayer(int requested, bool materialReady) noexcept {
        if (requested > int(PictureLayer::overdraw) && !materialReady)
            return PictureLayer::finished;
        return PictureLayer(requested);
    }

    std::optional<Picture> picture;
    Pending pending{};
    Submission(Pending wait) : pending(std::move(wait)) {}
    Submission(Picture result) : picture(std::move(result)) {}
};
} // namespace engine::gpu::passes
