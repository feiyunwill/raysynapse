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

// Whether the adapter can run these passes for this camera.
struct LightPrograms {
    bool points, contacts, occlusion;
};
// Where a view keeps its light in the buffer of local lights, behind the probes: the points of smooth light, which need
// the depth first, then the shade of every pixel.
struct Lights {
    AmbientOcclusion occlude;
    lighting::Points points;
    occlusion::Choice occluder;     // What the camera reads as occlusion.
    detail::ContactLights touching; // The lights whose contact shadows fit. Traced shadows may still replace them.
    std::uint64_t first, shade;

    // What the view needs of the buffer. None when it reads only the local lights.
    template<class Packet>
    [[nodiscard]] std::uint64_t bytes(const Packet& packet, bool contact, const lighting::Bounce& bounce) const {
        if (!points.bytes && !contact && !packet.diffuseOffset)
            return 0;
        const auto marks = contact ? detail::contactBytes(packet.temporal.width, packet.temporal.height, touching.lamps) : 0;
        return (std::max)(shade + marks, first + bounce.scratch());
    }
    // Fills the constants of the camera, which hold the depth direction that draws, and returns what the pass draws.
    template<class Constants, class Packet, class Effects>
    [[nodiscard]] detail::ContactPlan contact(Constants& frame, const Packet& packet, const Effects& effects, bool reverse) const {
        return contactView(frame, effects, touching, packet.lightWords, packet.shadowWords, packet.temporal.width,
                           packet.temporal.height, reverse, unsigned(shade / 4));
    }
};
// `holds` tells whether the camera draws the depth that points stand on. It is asked only for a view that wants them.
template<class Packet, class Effects, class Constants, class Holds>
[[nodiscard]] Lights lights(const Packet& packet, const Effects& effects, const Constants& frame, const lighting::Room& room,
                            const LightPrograms& has, Holds&& holds) {
    const glm::uvec2 size{packet.temporal.width, packet.temporal.height};
    const bool probes = packet.diffuseField != 0;
    const auto occlude = detail::supportedOcclusion(effects.ambientOcclusion, probes);
    const auto points = lighting::points(effects, size, occlude, has.points, probes, has.occlusion, room, holds);
    const auto shade = mixed::coverageStart(room.first + points.bytes);
    const auto touching = has.contacts ? mixed::contactLights(contactShown(effects, frame, packet.shadowWords), {size.x, size.y},
                                                              room.remaining(shade))
                                       : detail::ContactLights{};
    return {occlude, points, occlusion::choose(points, occlude, has.occlusion, packet.mirror.index != UINT32_MAX),
            touching, room.first, shade};
}

} // namespace passes::view
} // namespace engine::gpu
