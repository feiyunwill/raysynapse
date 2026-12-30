// SPDX-License-Identifier: MIT
#pragma once
#include "../upscaling/plan.hpp"
#include "../volume.hpp"

namespace engine::gpu::passes::bridge {
using upscaling::Extent;

// upscale-bridge.slang. Compose and snapshot both read the render rectangle,
// including when the attachments also cover the larger display rectangle.
struct alignas(16) Constants {
    Extent render, output;
    unsigned fromFsr, photometric;
    std::array<unsigned, 2> padding{};
};
static_assert(sizeof(Constants) == 32 && offsetof(Constants, fromFsr) == 16);

constexpr Constants prepare(Extent render, Extent output, bool reconstructed, bool photometric) {
    if (!render.width || !render.height || output.width < render.width || output.height < render.height)
        throw std::invalid_argument("Invalid upscale bridge rectangle");
    return {render, output, unsigned(reconstructed), unsigned(photometric)};
}

constexpr Extent groups(Extent render) {
    if (!render.width || !render.height)
        throw std::invalid_argument("Empty upscale dispatch");
    return {1 + (render.width - 1) / 8, 1 + (render.height - 1) / 8};
}

// The previous reflected picture is read before cloud drift, then the
// pre-composite snapshot takes that storage. Saving the new reflection
// must wait until the composite has consumed the snapshot. DLSS takes a
// bias hint from the attached mask without borrowing the snapshot.
struct Masks {
    bool snapshot, composite, saveReflection, volumes;
};
constexpr Masks masks(bool reconstruct, bool copies, bool cloudy, bool smoke, bool reflecting,
                      bool biasHint = false) {
    if (!reconstruct)
        return {};
    const bool composite = !biasHint && (copies || cloudy || smoke);
    const bool save = !biasHint && reflecting;
    return {composite || save, composite, save, smoke};
}

// upscale-vendor.slang writes either two independent channels for a signed
// FidelityFX provider or the maximum into one DLSS bias image. Check the
// prepared outputs before adding any transitions to the scene list.
enum class Split : unsigned { reactiveAndComposition = 0, biasHint = 1 };
constexpr Split split(UpscaleActive provider, bool reactive, bool composition, bool bias) {
    if ((provider == UpscaleActive::fsr4 || provider == UpscaleActive::fsr31Runtime) && reactive &&
        composition && !bias)
        return Split::reactiveAndComposition;
    if (provider == UpscaleActive::dlss && bias && !reactive && !composition)
        return Split::biasHint;
    throw std::logic_error("Prepared mask outputs do not match the upscaling provider");
}

// Gas has no rigid motion. Sparks can escape the projected box and need
// the whole view. A full attachment clear already covers subsequent boxes.
enum class Coverage { draw, clear };
template <class Mark>
void reactive(const detail::VolumeFrame& frame, glm::uvec2 size, Coverage operation, Mark mark) {
    const auto limit = glm::ivec2(size);
    for (const auto& job : frame.jobs) {
        if (!job.visible)
            continue;
        const bool sparks = job.view.sparks.x > 0;
        const auto low = sparks ? glm::ivec2(0) : glm::max(job.rect.low, glm::ivec2(0));
        const auto high = sparks ? limit : glm::min(job.rect.high, limit);
        if (high.x <= low.x || high.y <= low.y)
            continue;
        mark(
            std::array{unsigned(low.x), unsigned(low.y), unsigned(high.x - low.x), unsigned(high.y - low.y)});
        if (sparks && operation == Coverage::clear)
            break;
    }
}
} // namespace engine::gpu::passes::bridge
