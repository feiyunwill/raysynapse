// SPDX-License-Identifier: MIT
#pragma once
#include "../render/scene.hpp"
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace engine::gpu::detail {
// Which program draws a material. -1 is the stock one and a host shader has its index in Quality::shaders. With
// Quality::lobes, `stock` is the program of lobed stock materials, behind all of those. The host shaders of
// `hosts`, see lobedShaders, have one each for their lobed materials after it, in the same order.
struct LobeRoute {
    int stock = -1;
    std::span<const uint8_t> hosts;
    LobeRoute(int stockProgram = -1, std::span<const uint8_t> lobedHosts = {}) : stock(stockProgram), hosts(lobedHosts) {}
    // Whether the lobes of a material with this shader can draw at all.
    [[nodiscard]] bool keeps(int shader) const {
        return shader < 0 || (stock >= 0 && size_t(shader) < hosts.size() && hosts[size_t(shader)]);
    }
    [[nodiscard]] int program(const render::Material& m) const {
        return stock >= 0 && keeps(m.shader) && m.lobes.active() ? stock + 1 + m.shader : m.shader;
    }
    [[nodiscard]] bool lobed(int program) const { return stock >= 0 && program >= stock; }
    // The host shader behind a program, or -1.
    [[nodiscard]] int host(int program) const { return lobed(program) ? program - stock - 1 : program; }
};

inline bool transmissive(const render::Material& m, const LobeRoute& route = {}) {
    return m.lobes.transmission > 0 && route.keeps(m.shader);
}
inline bool anyTransmissive(std::span<const unsigned> ids, const render::Scene& scene, const LobeRoute& route = {}) {
    return std::ranges::any_of(ids, [&](unsigned id) { return transmissive(scene.materials[scene.draws.at(id).material], route); });
}
inline bool seesBehind(std::span<const uint8_t> seeing, int shader) {
    return shader >= 0 && size_t(shader) < seeing.size() && seeing[size_t(shader)];
}
// `seeing` is that of seeingShaders.
inline bool anySeeing(std::span<const unsigned> ids, const render::Scene& scene, std::span<const uint8_t> seeing) {
    return !seeing.empty() && std::ranges::any_of(ids, [&](unsigned id) {
        return seesBehind(seeing, scene.materials[scene.draws.at(id).material].shader);
    });
}

// Within a lobe run, emit the surfaces of the opaque pass and keep those of a later one, in their
// original order: the transmissive ones for after the scene-colour copy, and the scattering ones for
// the pass that keeps their light apart. Null keeps none.
template <class Emit>
void holdLobes(std::span<const unsigned> ids, const render::Scene& scene, std::vector<unsigned>* glass,
               std::vector<unsigned>* skin, Emit&& emit) {
    size_t first = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto& lobes = scene.materials[scene.draws.at(ids[i]).material].lobes;
        auto* const later = lobes.transmission > 0 ? glass : lobes.scatter > 0 ? skin : nullptr;
        if (!later)
            continue;
        if (i > first)
            emit(ids.subspan(first, i - first));
        later->push_back(ids[i]);
        first = i + 1;
    }
    if (first < ids.size())
        emit(ids.subspan(first));
}
} // namespace engine::gpu::detail
