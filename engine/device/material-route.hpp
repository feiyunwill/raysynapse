// SPDX-License-Identifier: MIT
#pragma once
#include "../render/scene.hpp"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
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

// Split an ordered pass where the program changes. Instanced runs share a material, so a split never divides one.
// Emit receives the program of LobeRoute.
template <class Emit>
void splitShaders(std::span<const unsigned> ids, const render::Scene& scene, bool custom, const LobeRoute& route, Emit&& emit) {
    if (ids.empty())
        return;
    if (!custom) {
        emit(ids, -1);
        return;
    }
    const auto shader = [&](unsigned id) { return route.program(scene.materials.at(scene.draws.at(id).material)); };
    size_t first = 0;
    int active = shader(ids.front());
    for (size_t i = 1; i < ids.size(); ++i) {
        const int next = shader(ids[i]);
        if (next != active) {
            emit(ids.subspan(first, i - first), active);
            first = i;
            active = next;
        }
    }
    emit(ids.subspan(first), active);
}
template <class Emit>
void splitShaders(std::span<const unsigned> ids, const render::Scene& scene, bool custom, Emit&& emit) {
    splitShaders(ids, scene, custom, -1, std::forward<Emit>(emit));
}
// Within a lobe run, tell glass from the rest, in order. What stands behind glass shows through it, so
// glass never writes its depth first.
template <class Emit>
void splitGlass(std::span<const unsigned> ids, const render::Scene& scene, Emit&& emit) {
    const auto glass = [&](unsigned id) { return scene.materials.at(scene.draws.at(id).material).lobes.transmission > 0; };
    for (size_t first = 0, i = 0; first < ids.size(); first = i) {
        const bool clear = glass(ids[first]);
        while (i < ids.size() && glass(ids[i]) == clear)
            ++i;
        emit(ids.subspan(first, i - first), clear);
    }
}
// Choose from the resolved instances each frame. Preserve sorted draw IDs and
// split before the backend can batch consecutive draws by material alone.
template <class States, class Emit>
void splitCoverage(std::span<const unsigned> ids, const auto& masked,
                   const States& ordinary, const std::optional<States>& cutouts, Emit&& emit,
                   const std::type_identity_t<States>* integrated = nullptr,
                   const std::type_identity_t<States>* uncut = nullptr) {
    if (ids.empty())
        return;
    if (!cutouts && !integrated && !uncut) {
        emit(ids, ordinary);
        return;
    }
    // Alpha testing always retains its own pipeline, including legacy pixel-frequency masks.
    // uncut holds the states for draws without a cutoff, where the backend has its own for them.
    const auto& solid = integrated ? *integrated : uncut ? *uncut : ordinary;
    const auto& coverage = cutouts ? *cutouts : ordinary;
    size_t first = 0;
    bool active = masked(ids.front());
    for (size_t i = 1; i < ids.size(); ++i) {
        const bool next = masked(ids[i]);
        if (next != active) {
            emit(ids.subspan(first, i - first), active ? coverage : solid);
            first = i;
            active = next;
        }
    }
    emit(ids.subspan(first), active ? coverage : solid);
}
} // namespace engine::gpu::detail
