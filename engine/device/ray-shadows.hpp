// SPDX-License-Identifier: MIT
#pragma once
// Ray-traced shadows of the sun and of lamps, the part without a device: the settings, the constants of the
// passes and which triangles rays see. d3d12/ray-shadows.hpp records them and shaders/ray-shadows.slang draws.
// See docs/ray-traced-shadows.md.
#include "ambient-occlusion.hpp"
#include "../render/shadow-pages.hpp"
#include "contact-shadows.hpp"
#include "diffuse-mesh.hpp"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace engine::gpu {
// Automatic chooses hardware queries if available. Required fails explicitly.
enum class Tracing { raster, automatic, required };
// Rays find what stands between a pixel and its light, so a shadow is as fine as the mesh that throws it. They
// replace the shadow maps where a card can trace. Photometric raster only.
struct RayShadows {
    bool enabled = false;
    unsigned lamps = 4; // How many lamps with a shadow map are traced: those that light the view most. [0, 4].
    unsigned rays = 8;  // More rays for a pixel at the edge of a shadow, after the first one. [1, 256]. Above 32 no filter runs.
    bool operator==(const RayShadows&) const = default;
};
// What drew the shadows of a view that asked for rays.
struct RayShadowState {
    bool drawn = false;             // Rays did. The shadow maps and contact shadows did otherwise.
    unsigned lamps = 0;             // How many lamps were among them.
    std::uint64_t triangles = 0;    // Of the different meshes that rays can hit now.
    std::uint64_t bytes = 0;        // Memory of their trees.
    std::string_view reason;        // Why rays did not draw. Empty when they did, and when nobody asked.
};

namespace detail {
inline void validateRays(const RayShadows& r) {
    if (r.lamps > contactSlots)
        throw std::invalid_argument("RayShadows::lamps must be at most 4");
    if (r.rays < 1 || r.rays > 256)
        throw std::invalid_argument("RayShadows::rays must be in [1, 256]");
}

// The triangles of a mesh that rays meet. `levels` holds what render::RayVersions chose, from the first animated draw on: 0
// for every triangle, or which of its simpler versions, from 1.
inline render::Draw rayDraw(const render::Scene& scene, const render::shadows::State& caster, std::span<const std::uint8_t> levels, std::size_t id) {
    auto draw = scene.draws[id];
    if (id < scene.deform.firstDraw || id - scene.deform.firstDraw >= levels.size())
        return draw;
    if (const auto level = levels[id - scene.deform.firstDraw]; level && level <= caster.levels.size())
        draw.firstIndex = caster.levels[level - 1].firstIndex + caster.levelShift, draw.indexCount = caster.levels[level - 1].indexCount;
    return draw;
}

// Constants of shaders/ray-shadows.slang, one block per view and frame.
struct alignas(16) RayFrame {
    // The place of a pixel, from the eye: its three parts at the middle of the picture and one step across and
    // down in clip space, for an axial distance of one. A parallel view adds `forward` times the distance.
    glm::vec4 centre{0}, across{0}, down{0}; // w: scale and offset from depth value to inverse axial distance, value of an empty pixel.
    glm::vec4 forward{0};                    // w: 1 in a parallel view.
    glm::vec4 eye{0};                        // w: metres across a pixel at an axial distance of one, or everywhere in a parallel view.
    glm::uvec4 layout{0};                    // First word of the shade in the light words, width, height, lights.
    glm::vec4 settle{0};                     // How far triangles stray, rays at an edge, 1 for a filter, how many pixels deep light may run below a face.
    struct Light {
        glm::vec4 place{0}; // To the sun, or the lamp from the eye. w: 1 for a lamp.
        glm::vec4 shape{0}; // Radius over the distance for the sun, radius of a lamp, its range, its slot from 1.
        glm::vec4 cone{0, 0, 0, -1}; // The axis of a spot and the cosine where its light ends.
    };
    std::array<Light, 1 + contactSlots> lights{};
};
static_assert(sizeof(RayFrame) == 352);

// How far triangles may stray from what the picture shows, in metres. Far from the origin the rounding of positions is more
// than the millimetre that a simpler version of a mesh may be off.
inline float rayStray(glm::vec3 eye) { return std::max(.001f, glm::length(eye) * render::shadows::detail::ROUNDING); }

inline RayFrame rayFrame(const glm::mat4& viewProjection, glm::vec3 eye, unsigned width, unsigned height, bool reverse, unsigned first) {
    const auto view = occlusionFrame(viewProjection, eye, {}, width, height, {}, false, false, 0, reverse);
    const glm::dmat4 back(view.unproject);
    const glm::dvec3 forward(view.forward);
    const bool parallel = view.forward.w > 0;
    const auto point = [&](double x, double y, double depth) {
        const glm::dvec4 h = back * glm::dvec4(x, y, depth, 1);
        return glm::dvec3(h) / h.w;
    };
    // The matrix is rounded, so far from the origin its lines meet up to a millimetre beside the eye. A point close to the
    // eye, divided by its distance, carries that to the ground many times over. There the way between two points of a line
    // says where it goes. Where the lift does not grow, within 1,048 m, the point stays, so that no picture there changes.
    const bool distant = !parallel && rayStray(eye) > .001f;
    const auto at = [&](double x, double y) {
        const glm::dvec3 p = distant ? point(x, y, .25) - point(x, y, .5) : point(x, y, .5);
        const double axial = glm::dot(p, forward);
        return parallel ? p - forward * axial : p / axial;
    };
    const auto centre = at(0, 0), across = at(1, 0) - centre, down = at(0, 1) - centre;
    RayFrame f;
    f.centre = {glm::vec3(centre), view.depth.x};
    f.across = {glm::vec3(across), view.depth.y};
    f.down = {glm::vec3(down), view.depth.z};
    if (distant) { // The same for the depth, whose distance counts from where the lines meet.
        const glm::dmat4 vp(viewProjection);
        double z[2], key[2];
        for (int i = 0; i < 2; ++i) {
            const glm::dvec4 clip = vp * glm::dvec4(glm::dvec3(eye) + forward * (1. + i), 1);
            z[i] = clip.z / clip.w, key[i] = 1 / clip.w;
        }
        const double scale = (key[1] - key[0]) / (z[1] - z[0]);
        f.centre.w = float(scale), f.across.w = float(key[0] - scale * z[0]);
    }
    f.forward = view.forward;
    f.eye = {eye, float(2 * glm::length(down) / height)};
    f.layout = {first, width, height, 0};
    return f;
}
} // namespace detail
} // namespace engine::gpu
