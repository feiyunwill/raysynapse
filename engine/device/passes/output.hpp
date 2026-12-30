// SPDX-License-Identifier: MIT
#pragma once

#include "../field.hpp"
#include "../hud.hpp"
#include "../outline.hpp"
#include "../output.hpp"
#include "../rhi/types.hpp"
#include <array>
#include <span>

namespace engine::gpu {
struct Effects;
struct ResolveFrame;
namespace detail {
struct Constants;
}
} // namespace engine::gpu

namespace engine::gpu::passes::output {

// A window can change encoding while the same pipeline still renders SDR
// targets. Only window frames count towards automatic display reevaluation.
[[nodiscard]] inline bool checkDisplay(Hdr mode, bool window, unsigned& checks, bool lost = false) noexcept {
    if (lost)
        return mode != Hdr::off;
    return window && mode == Hdr::available && ++checks >= 30;
}

// Display codes stay unchanged on SDR and the browser canvas. A native
// scRGB surface takes linear light scaled by diffuse white. Never scale alpha.
[[nodiscard]] inline glm::vec4 clearColor(glm::vec4 clear, float white) {
    if (white > 0) {
        for (int c = 0; c < 3; ++c) {
            const float x = std::max(clear[c], 0.f);
            clear[c] = (x <= .04045f ? x / 12.92f : std::pow((x + .055f) / 1.055f, 2.4f)) * white;
        }
    }
    return clear;
}

// Only the final resolve reads host parameters. A staged but disabled
// program still needs a bypass block on devices with a fixed resolve PSO.
enum class Resolve { stock, custom, field };

[[nodiscard]] inline Resolve resolve(bool field, bool enabled) {
    if (field && enabled)
        throw std::invalid_argument("Field and custom resolve cannot share the same camera");
    return field ? Resolve::field : enabled ? Resolve::custom : Resolve::stock;
}

[[nodiscard]] detail::Constants resolveFrame(const detail::Constants&, glm::vec3 ambient,
                                              const ResolveFrame&, const FieldFrame&, FieldProgram);

// The caller owns the effects until the view has finished recording. Actual
// frame and resolve layouts are translated in the shared device policy.
struct Mapping {
    const Effects& effects;
    bool hdr, rain, automatic, pyramid, defocused, sharpen;

    Mapping(const Effects&, unsigned slot, bool high, bool drops, bool layers);

    [[nodiscard]] bool linear(bool available, bool revisit = false) const {
        return available && (revisit || rain || automatic || hdr || pyramid || defocused || sharpen);
    }

    // The state slot is relative to the bound buffer (zero with a per-view slice).
    [[nodiscard]] detail::OutputFrame frame(detail::Constants& camera, float pre, float historyScale,
                                             bool cut, unsigned stateSlot, rhi::Extent view, float headroom,
                                             float scale, std::uint64_t number, bool depthInAlpha = false) const;
};

// A meter invocation covers 2x2 pixels in a 16x16 group. Preserve the
// existing padded encoders' empty edge group at exact multiples of 32.
enum class MeterEdge { tight, padded };
[[nodiscard]] inline rhi::Extent meter(rhi::Extent view, MeterEdge edge) {
    const auto groups = [edge](unsigned pixels) {
        return pixels / 32 + unsigned(edge == MeterEdge::padded || pixels % 32);
    };
    return {groups(view.width), groups(view.height)};
}

// These operations only blend into the displayed colour. They never write
// camera feedback. A host draw is always last and never runs on a target.
enum class Layer { outline, debug, hud, last };

class Overlays {
  public:
    const bool outline, debug, hud, last;

    Overlays(unsigned slot, bool mark, bool shapes, bool quads, bool host)
        : outline(mark), debug(shapes), hud(!slot && quads), last(!slot && host) {
        if (slot > maxTargets)
            throw std::invalid_argument("Invalid output view slot");
        if (outline)
            order[count++] = Layer::outline;
        if (debug)
            order[count++] = Layer::debug;
        if (hud)
            order[count++] = Layer::hud;
        if (last)
            order[count++] = Layer::last;
    }

    [[nodiscard]] bool separate(bool foreground, bool linear) const {
        return outline || debug || (foreground && !linear) || last;
    }
    [[nodiscard]] std::span<const Layer> layers() const { return {order.data(), count}; }

  private:
    std::array<Layer, 4> order{};
    unsigned count = 0;
};

// Stencil marks always use the source shape. Material lobes are irrelevant.
template<class Emit>
void marks(const detail::OutlineWork& work, Emit&& emit) {
    for (const auto& run : work.runs)
        emit(run.outline, std::span(work.draws).subspan(run.first, run.count));
}

} // namespace engine::gpu::passes::output
