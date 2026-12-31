// SPDX-License-Identifier: MIT
#pragma once
#include "lighting.hpp"
#include "mixed.hpp"
#include "occlusion.hpp"

namespace engine::gpu {
enum class ScatterMode;

// What a view draws and where it keeps its light, decided before the first command. The adapters make room for the
// result and record it. Nothing here allocates. The packet and the settings are template arguments because a pass does
// not include the pipeline. transport.hpp holds the functions that read them.
namespace passes::view {

// The programs that an adapter has for surfaces.
struct Programs {
    int lobes = -1; // That of lobed stock materials. See detail::LobeRoute.
    std::span<const uint8_t> lobedHosts, seeing;
    bool scatter = false; // The pass that blurs the light below skin.
};
struct Surfaces {
    detail::LobeRoute route; // Which program draws a surface, with and without its lobes.
    bool inspect;            // Finish::layers counts surfaces.
    mixed::Copies copies;    // Glass shows a copy of the solid scene, and so do host shaders that look behind them.
    ScatterMode scatter;
};
// `fits` tells whether the target has memory for that blur. It is asked only when a surface needs it.
template<class Packet, class Effects, class Fits>
[[nodiscard]] Surfaces surfaces(const render::Scene& scene, std::span<const unsigned> opaque, const Packet& packet,
                                const Effects& effects, const Programs& has, Fits&& fits) {
    const auto route = effects.disableLobes ? detail::LobeRoute{} : detail::LobeRoute{has.lobes, has.lobedHosts};
    const bool lobes = route.stock >= 0, inspect = effects.finish.debug == decltype(effects.finish)::layers;
    return {route, inspect, mixed::copies(scene, opaque, packet.transparent, has.seeing, route, lobes, lobes, inspect),
            selectScatter(scene, opaque, packet.transparent, route, effects, lobes, has.scatter, fits)};
}

} // namespace passes::view
} // namespace engine::gpu
