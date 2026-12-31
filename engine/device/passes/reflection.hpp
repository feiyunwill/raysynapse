// SPDX-License-Identifier: MIT
#pragma once
#include "../reflections.hpp"

namespace engine::gpu::passes::reflection {

using History = detail::ReflectionHistory;

// Only cameras with independently switched history storage report its
// validity and size class. An ordinary temporal reset need not cut a mirror.
struct Source {
    bool valid = true, previous = true;
    bool wasEnlarged = false, enlarged = false;
};

[[nodiscard]] constexpr bool cut(bool effectCut, bool fsr, bool reset, Source live = {}) {
    return effectCut || !live.valid || (fsr && (!live.previous || reset)) || live.wasEnlarged != live.enlarged;
}

// One attempt, including the disabled path. No persistent state changes
// while recording. A rejected view or scene-only prefix drops this value.
struct Trace {
    bool active = false;
    bool usable = false;
    float strength = 0;
    std::uint32_t index = 0;
    History next{};

    [[nodiscard]] detail::ReflectionConstants constants(const History& previous,
                                                        const render::Perspective& camera, const ScreenReflections& settings,
                                                        glm::uvec2 raster, unsigned levels, bool accumulating,
                                                        bool wet) const {
        auto result = detail::reflectionConstants(previous.source, usable, strength, settings,
                                                  index, {raster, next.source.size});
        result.march.w = float(levels);
        if (wet)
            detail::reflectWet(result);
        result.currentEye = {camera.eye, camera.orthographic() ? 1.f : 0.f};
        result.currentForward = {camera.forward, accumulating ? 1.f : 0.f};
        return result;
    }

    void submitted(History& destination) const noexcept { destination = next; }
};

[[nodiscard]] inline Trace prepare(const History& previous, float strength,
                                   const render::Perspective& camera, float gain, glm::uvec2 output,
                                   bool cut, const detail::Mirror& mirror) {
    Trace attempt;
    attempt.strength = strength;
    attempt.active = strength > 0;
    attempt.usable = attempt.active && previous.source.usable(cut, output);
    attempt.index = cut ? 0u : previous.frame;
    attempt.next.frame = attempt.active ? attempt.index + 1u : previous.frame;
    attempt.next.source.store(camera, gain, output, !attempt.active, mirror);
    return attempt;
}

enum class Chain { mirror, previous };

// The steps of one trace, in the order of every device. A chain without levels
// is left out, as is the mirror's own history.
struct Steps {
    bool resolve = false;
    unsigned mirror = 0, previous = 0; // Levels to reduce.
};

// The device records the commands of a step and what the next one waits for:
//   reset()               one group empties the tiles and their dispatch
//   resolve()             this frame's mirror goes into its history
//   reduce(chain, level)  one level of a mirror or of the picture before
//   filtered(chain)       all its levels can be read
//   classify()            finds the tiles with something to trace
//   trace()               as many groups as classify() asked for
template<class Device>
void record(const Steps& steps, Device&& device) {
    const auto filter = [&](Chain chain, unsigned levels) {
        for (unsigned level = 0; level < levels; ++level)
            device.reduce(chain, level);
        if (levels)
            device.filtered(chain);
    };
    device.reset();
    if (steps.resolve)
        device.resolve();
    filter(Chain::mirror, steps.mirror);
    device.classify();
    filter(Chain::previous, steps.previous);
    device.trace();
}

// The commands above, each a callable of its own.
template<class Reset, class Resolve, class Reduce, class Filtered, class Classify, class Trace>
struct Commands {
    Reset reset;
    Resolve resolve;
    Reduce reduce;
    Filtered filtered;
    Classify classify;
    Trace trace;
};

} // namespace engine::gpu::passes::reflection
