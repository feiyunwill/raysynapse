#pragma once
// The blur of light under scattering surfaces (Quality::scatterBlur).
// See shaders/scatter.slang and render::lobes::scatterKernel.
#include "../render/lobes.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace engine::gpu::detail {
inline constexpr unsigned scatterMaxLevels = 7;
// The light and its copies, each at half the size of the one before. The widest tap that matters stands
// for about 50 pixels with a face that fills a 1080p view.
constexpr unsigned scatterLevels(glm::uvec2 view) {
    unsigned levels = 1;
    while (levels < scatterMaxLevels && std::min(view.x, view.y) >> levels)
        ++levels;
    return levels;
}
// One side of the images that have copies: a whole number of texels in the smallest. A side that does not
// halve evenly would shift each copy against the one before.
constexpr unsigned scatterPadded(unsigned side, glm::uvec2 view) {
    const unsigned step = 1u << (scatterLevels(view) - 1);
    return (side + step - 1) / step * step;
}
// Mirrors ScatterFrame of scatter.slang.
struct ScatterFrame {
    static constexpr unsigned TAPS = render::lobes::scatterTaps + 1;
    glm::vec4 lens{0};
    glm::vec4 area{0};
    std::array<glm::vec4, render::lobes::scatterProfiles> distance{};
    std::array<glm::vec4, render::lobes::scatterProfiles * TAPS> kernel{};

    // The kernels of a frame's materials. Works out only those that changed.
    void profiles(std::span<const glm::vec3> list) {
        // Six times the widest distance: hardly any light gets that far.
        lens.w = 0;
        for (const auto& metres : list)
            lens.w = std::max(lens.w, 6 * std::max({metres.r, metres.g, metres.b}));
        for (std::size_t i = 0; i < list.size() && i < distance.size(); ++i) {
            if (glm::vec3(distance[i]) == list[i])
                continue;
            distance[i] = glm::vec4(list[i], 0);
            const auto taps = render::lobes::scatterKernel(list[i]);
            for (unsigned k = 0; k < TAPS; ++k)
                kernel[i * TAPS + k] = taps[k];
        }
    }
    // A view of `size` pixels in images of `storage` pixels.
    void view(const glm::mat4& viewProjection, glm::uvec2 size, glm::uvec2 storage) {
        storage = {scatterPadded(storage.x, storage), scatterPadded(storage.y, storage)};
        const auto row = [&](int r) {
            return glm::vec3(viewProjection[0][r], viewProjection[1][r], viewProjection[2][r]);
        };
        lens = {glm::length(row(0)) * float(size.x) * .5f, glm::length(row(1)) * float(size.y) * .5f,
                row(3) == glm::vec3(0) ? 1.f : 0.f, lens.w};
        area = {float(size.x), float(size.y), 1.f / float(storage.x), 1.f / float(storage.y)};
    }
};
static_assert(sizeof(ScatterFrame) == 2080);
// Texels of copy `level` that hold a part of `side` pixels.
constexpr unsigned scatterSide(unsigned side, unsigned level) {
    return (side + (1u << level) - 1) >> level;
}
// Light and colour for each sample, and two images of the light with their copies.
constexpr std::uint64_t scatterBytes(std::uint64_t width, std::uint64_t height, unsigned samples) {
    const glm::uvec2 view(width, height);
    std::uint64_t bytes = width * height * samples * (8 + 4);
    for (unsigned i = 0; i < scatterLevels(view); ++i)
        bytes += std::uint64_t(scatterPadded(view.x, view) >> i) * (scatterPadded(view.y, view) >> i) * 2 * 8;
    return bytes;
}
} // namespace engine::gpu::detail

namespace engine::gpu::passes::scatter {

// Each target shares a budget with every other target. A replacement
// charges its new scratch once. The window has its own reservation.
template<class Resident>
[[nodiscard]] bool fits(unsigned slot, bool resident, glm::uvec2 size, unsigned samples,
                        std::size_t targets, std::uint64_t room, Resident&& bytes) {
    if (slot > targets || targets > UINT32_MAX)
        throw std::invalid_argument("Unknown scattering target");
    if (!slot || resident)
        return true;
    for (unsigned index = 0; index < targets; ++index) {
        const auto used = bytes(index, index + 1 == slot);
        if (used > room)
            return false;
        room -= used;
    }
    return detail::scatterBytes(size.x, size.y, samples) <= room;
}

enum class Kernel : unsigned { gather, across, along, halve };
struct Program {
    const char* name;
    const char* entry;
    bool perSample, additive;
};
inline constexpr std::array programs{
    Program{"scatter-gather", "psGather", true, false},
    Program{"scatter-across", "psAcross", true, false},
    Program{"scatter-along", "psAlong", true, true},
    Program{"scatter-halve", "psHalve", false, false},
};

struct Camera {
    std::uint64_t color, motion, depth;
    bool operator==(const Camera&) const = default;
    void check(Camera current) const {
        if (current != *this)
            throw std::invalid_argument("Scattering camera attachments changed");
    }
};
struct Image {
    std::uint64_t id;
    glm::uvec2 size;
    unsigned samples, levels;
};
struct Storage {
    Image lit, pigment;
    std::array<Image, 2> light;
};
struct Step {
    Kernel kernel;
    unsigned axis, level;
    glm::uvec2 viewport;
};

// Surface draws load the three existing camera attachments and clear lit
// and pigment. The two reductions each read only the preceding mip. Across
// samples the first chain and Along adds both chains back to camera colour.
class Schedule {
  public:
    Schedule(Camera camera, const Storage& storage, glm::uvec2 allocation, glm::uvec2 raster, unsigned samples)
        : area(raster), levels(detail::scatterLevels(allocation)) {
        if (!area.x || !area.y || area.x > allocation.x || area.y > allocation.y ||
            (samples != 1 && samples != 4))
            throw std::invalid_argument("Invalid scattering raster or sample count");
        const std::array names{camera.color, camera.motion, camera.depth, storage.lit.id, storage.pigment.id,
                               storage.light[0].id, storage.light[1].id};
        for (std::size_t i = 0; i < names.size(); ++i)
            if (!names[i] || std::find(names.begin(), names.begin() + i, names[i]) != names.begin() + i)
                throw std::invalid_argument("Missing or overlapping scattering image");
        for (const auto& target : {storage.lit, storage.pigment})
            if (target.size != allocation || target.samples != samples || target.levels != 1)
                throw std::invalid_argument("Scattering surface must match the camera");
        const glm::uvec2 padded{detail::scatterPadded(allocation.x, allocation),
                                detail::scatterPadded(allocation.y, allocation)};
        for (const auto& chain : storage.light)
            if (chain.size != padded || padded.x < area.x || padded.y < area.y ||
                chain.samples != 1 || chain.levels != levels)
                throw std::invalid_argument("Invalid scattering mip storage");
    }

    template<class Emit>
    void record(Emit&& emit) const {
        for (unsigned axis = 0; axis < 2; ++axis) {
            emit(Step{axis ? Kernel::across : Kernel::gather, axis, 0, area});
            for (unsigned i = 1; i < levels; ++i)
                emit(Step{Kernel::halve, axis, i, {detail::scatterSide(area.x, i), detail::scatterSide(area.y, i)}});
        }
        emit(Step{Kernel::along, 0, 0, area});
    }

  private:
    const glm::uvec2 area;
    const unsigned levels;
};
} // namespace engine::gpu::passes::scatter
