// SPDX-License-Identifier: MIT
#pragma once
#include "../weather.hpp"

namespace engine::gpu::passes::weather {

// These caches are updated while recording. A submitted prefix owns its
// changes even when the surface is unavailable. On unwind, leave neither
// cache pointing at work the device never received.
template <class Sky, class Weather>
class Recording {
  public:
    Recording(Sky* sky, Weather* rain) : sky_(sky), rain_(rain) {}
    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;
    ~Recording() {
        if (sky_)
            sky_->abandon();
        if (rain_)
            rain_->abandon();
    }
    void submitted() noexcept {
        sky_ = nullptr;
        rain_ = nullptr;
    }

  private:
    Sky* sky_;
    Weather* rain_;
};

// The packed heights and coarse squares write disjoint intervals of one
// buffer. The mask consumes the squares. Lightning updates only its tail.
enum class Roof { pack, squares, mask };
struct Step {
    Roof pass;
    glm::uvec3 groups;
};
inline constexpr auto edge = detail::shelterAcross;
inline constexpr auto coarse = edge / detail::shelterSquare;
inline constexpr std::array shelter{
    Step{Roof::pack, {edge / 32, edge / 8, 1}},
    Step{Roof::squares, {coarse / 16, coarse / 8, 1}},
    Step{Roof::mask, {edge / 64, edge / 8, 1}},
};
inline constexpr unsigned shadeGroups = detail::shadeAcross / 64;

struct Transfer {
    std::uint64_t source = 0, target = 0, bytes = 0;
};
struct Uploads {
    Transfer heights;
    std::uint64_t ground = 0, medium = 0;
    bool tile = false;
};

// A view switch, changed map or relocated air volume needs the complete
// shelter. The owner publishes its generation when the copy is accepted.
inline Uploads uploads(const detail::AirTable& table, bool retile, bool replace, bool shade) {
    const auto at = [&](detail::AirPart part, std::uint64_t bytes) {
        const auto i = unsigned(part);
        const auto offset = 8ull * table.at[i];
        if (!offset)
            return offset;
        if (offset < detail::fogSampleOffset || offset > table.bytes || bytes > table.bytes - offset)
            throw std::invalid_argument("Weather section exceeds the air volume");
        for (auto k = i + 1; k < table.at.size(); ++k)
            if (table.at[k] && offset + bytes > 8ull * table.at[k])
                throw std::invalid_argument("Overlapping weather sections");
        return offset;
    };
    Uploads out;
    const auto map = at(detail::AirPart::shelter, detail::shelterBytes);
    if (map && (replace || shade)) {
        const auto start = replace ? 0 : detail::shadeAt;
        out.heights = {start, map + start, detail::shelterBytes - start};
    }
    out.ground = at(detail::AirPart::ground, detail::groundBytes);
    out.medium = at(detail::AirPart::weather, sizeof(detail::WeatherMediumFrame));
    out.tile = out.ground && retile;
    return out;
}

inline unsigned checkedDrops(unsigned count, unsigned drops) {
    if (count > detail::dropCapacity || count % 64 || drops > count)
        throw std::invalid_argument("Invalid precipitation dispatch or draw count");
    return count;
}

// Sample the resolved picture before drawing over it. The near drops and
// distant shells both read the first dispatch's lighting. The overlay uses a
// full-screen triangle followed by one four-corner instance per padded drop.
template <class Behind, class Near, class Veil>
void move(unsigned count, Behind behind, Near nearDrops, Veil veil) {
    if (!count)
        return;
    behind(glm::uvec3(detail::behindAcross, detail::behindDown, 1));
    nearDrops(glm::uvec3(count / 64, 1, 1));
    veil(glm::uvec3((detail::veilAcross + 7) / 8, (detail::veilDown + 7) / 8, detail::veilShells));
}

template <class Veil, class Paint>
void overlay(unsigned count, Veil veil, Paint paint) {
    if (count) {
        veil();
        paint(count);
    }
}
} // namespace engine::gpu::passes::weather
