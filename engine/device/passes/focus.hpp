// SPDX-License-Identifier: MIT
#pragma once

#include "../focus.hpp"
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace engine::gpu::passes::focus {

// Compact defocus is part of resolve. Only the layered technique records extra work.
[[nodiscard]] constexpr FocusTechnique select(bool enabled, bool reserved) noexcept {
    return detail::focusTechnique(enabled, reserved);
}

// The resolve and display passes own these two dedicated images. Both
// handoffs use parent storage identities, even when the API binds views.
struct Images {
    std::uint64_t picture, feedback;
    bool operator==(const Images&) const = default;
};

enum class Texture : unsigned { picture, feedback, level0, level1, level2, level3, shares, ranges, reach, behind, front, count };
enum class Kernel : unsigned { half, level, tiles, spread, gather, composite };
inline constexpr unsigned frameSlot = 0, firstRead = 1, firstWrite = 6, samplerSlot = 8;
inline constexpr unsigned maxReads = 6, maxWrites = 2;
inline constexpr unsigned textureCount = unsigned(Texture::count);
[[nodiscard]] constexpr bool integer(Texture image) { return image == Texture::shares; }
[[nodiscard]] constexpr const char* label(Texture image) {
    constexpr std::array labels{"Focus picture", "Focus feedback", "Focus level", "Focus level", "Focus level",
                                "Focus level", "Focus silhouettes", "Focus tiles", "Focus reach", "Focus behind", "Focus in front"};
    static_assert(labels.size() == textureCount);
    return labels.at(unsigned(image));
}

struct Program {
    const char* stem;
    const char* entry;
};
inline constexpr Program vertex{"output-vs", "vsOutput"};
inline constexpr std::array programs{
    Program{"focus-half", "focusHalf"}, Program{"focus-level", "focusLevel"},
    Program{"focus-tiles", "focusTiles"}, Program{"focus-spread", "focusSpread"},
    Program{"focus-gather", "focusGather"}, Program{"focus-ps", "psFocus"},
};

struct Step {
    unsigned index;
    Kernel kernel;
    unsigned occurrence;
    std::span<const Texture> reads, writes;

    [[nodiscard]] constexpr bool composite() const { return kernel == Kernel::composite; }
    [[nodiscard]] constexpr bool usesFeedback() const {
        return std::ranges::find(reads, Texture::feedback) != reads.end();
    }
    [[nodiscard]] constexpr Program program() const { return programs[unsigned(kernel)]; }
};

// Images in shader slot order. The composite loads the original picture as a
// color attachment and stores the RGB blend, preserving alpha for the meter.
// It neither samples the picture nor writes a storage image.
namespace bindings {
using enum Texture;
template<Texture... images>
inline constexpr std::array<Texture, sizeof...(images)> list{images...};
static_assert(detail::focusLevels == 4); // The gather shader binds four levels.
inline constexpr std::array steps{
    Step{0, Kernel::half,      0, list<picture, feedback>, list<level0, shares>},
    Step{1, Kernel::level,     0, list<level0>, list<level1>},
    Step{2, Kernel::level,     1, list<level1>, list<level2>},
    Step{3, Kernel::level,     2, list<level2>, list<level3>},
    Step{4, Kernel::tiles,     0, list<level0>, list<ranges>},
    Step{5, Kernel::spread,    0, list<ranges>, list<reach>},
    Step{6, Kernel::gather,    0, list<level0, level1, level2, level3, reach>, list<behind, front>},
    Step{7, Kernel::composite, 0, list<behind, front, reach, feedback, shares, level0>, {}},
};
} // namespace bindings
using bindings::steps;

[[nodiscard]] inline glm::uvec2 extent(Texture image, const detail::FocusSizes& sizes, glm::uvec2 full) {
    switch (image) {
    case Texture::picture:
    case Texture::feedback:
        return full;
    case Texture::level0:
    case Texture::level1:
    case Texture::level2:
    case Texture::level3:
        return sizes.levels[unsigned(image) - unsigned(Texture::level0)];
    case Texture::shares:
    case Texture::behind:
    case Texture::front:
        return sizes.layer;
    case Texture::ranges:
    case Texture::reach:
        return sizes.tiles;
    default:
        throw std::invalid_argument("Unknown focus image");
    }
}

[[nodiscard]] inline glm::uvec2 groups(const Step& step, const detail::FocusSizes& sizes) {
    if (step.writes.empty())
        throw std::invalid_argument("A focus dispatch requires a storage image");
    const auto size = extent(step.writes.front(), sizes, {});
    return (size + 7u) / 8u;
}

inline void validate(const detail::FocusSizes& sizes) {
    // Either parity of the original extent gives the same compute work.
    if (!sizes.layer.x || !sizes.layer.y || sizes.layer.x > UINT32_MAX / 2 || sizes.layer.y > UINT32_MAX / 2)
        throw std::invalid_argument("Invalid focus layer extent");
    const auto expected = detail::focusSizes(sizes.layer.x * 2, sizes.layer.y * 2);
    if (sizes.tiles != expected.tiles || !std::ranges::equal(sizes.levels, expected.levels))
        throw std::invalid_argument("Inconsistent focus pyramid or tile extent");
}

} // namespace engine::gpu::passes::focus
