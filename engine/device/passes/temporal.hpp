// SPDX-License-Identifier: MIT
#pragma once
#include "../output.hpp"
#include "../upscaling/fsr31.hpp"

namespace engine::gpu::passes::temporal {

// A frame number, cut and gain belong to a resolved picture. Preparing a
// camera or submitting a scene-only prefix must leave all three unchanged.
class ExposureFrame {
    detail::OutputTrack::View next;
    unsigned slot = UINT32_MAX;

  public:
    float pre = 1, scale = 1;

    float begin(detail::OutputTrack& track, unsigned view, float host, bool cut, bool automatic) {
        auto& current = track.views.at(view);
        next = current;
        pre = track.begin(view, host, cut, automatic);
        scale = track.historyScale(view, pre);
        std::swap(next, current);
        slot = view;
        return pre;
    }
    [[nodiscard]] std::uint64_t frames() const { return next.frames; }
    void submitted(detail::OutputTrack& track) noexcept {
        if (slot < track.views.size() && track.views[slot].generation == next.generation)
            track.views[slot] = next;
        slot = UINT32_MAX;
    }
};

// The low bits of finishBloom.w already describe bloom. The high bits
// select the temporal shader's filter and history format.
struct Feedback {
    bool enhanced, splitCoverage, unchangedSurfaces, accumulate, recoverEdges, resetDetail;

    [[nodiscard]] static constexpr bool recoversEdges(float packed) {
        return packed >= 8 && packed < 12;
    }

    // Only the output-sized thin layer uses this private coverage packing.
    template<class Frame>
    [[nodiscard]] static Frame foreground(const Frame& scene, unsigned width, unsigned height, bool split) {
        auto frame = scene;
        frame.finishBloom.w += 4.f;
        frame.reserved[2].z = float(width);
        frame.reserved[2].w = float(height);
        frame.reserved[3].w = split ? -1.f : -2.f;
        frame.spare[0].x = 0;
        return frame;
    }

    void configure(float& bloom, float& weight, glm::vec4& dimensions, unsigned width,
                   unsigned height) const {
        const float mode = accumulate ? 28.f : splitCoverage && unchangedSurfaces ? 20.f : 12.f;
        bloom += enhanced ? mode : recoverEdges ? 8.f : 4.f;
        if (resetDetail)
            weight = 0;
        dimensions.z = float(width);
        dimensions.w = float(height);
    }
};

struct Sample {
    std::array<float, 2> jitter{};
    double seconds = 0;
    float gain = 1;

    static Sample from(glm::vec2 uv, unsigned width, unsigned height, double time, float exposure) {
        return {{uv.x * float(width), uv.y * float(height)}, time, exposure};
    }
    [[nodiscard]] double elapsed(double now) const { return std::clamp(now - seconds, 0., 1.); }
};

// Scene motion already cancels projection jitter in current-to-previous
// top-left UV. The renderer's clip planes may be reversed.
inline upscaling::fsr31::Constants camera(const Sample& current, const Sample& previous, glm::vec2 clip,
                                          glm::vec2 half, unsigned phases, bool reversed, bool reset) {
    if (reversed)
        std::swap(clip.x, clip.y);
    const float q = clip.y / (clip.x - clip.y);
    upscaling::fsr31::Constants c;
    c.deviceToViewDepth = {-q, q * clip.x, half.x, half.y};
    c.tanHalfFov = half.x;
    c.jitter = current.jitter;
    c.previousJitter = previous.jitter;
    c.jitterPhaseCount = float(phases);
    c.deltaTime = float(previous.elapsed(current.seconds));
    c.deltaPreExposure = current.gain / previous.gain;
    c.invertedDepth = reversed;
    c.reset = reset;
    return c;
}

} // namespace engine::gpu::passes::temporal
