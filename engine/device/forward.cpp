// SPDX-License-Identifier: MIT
// Shared forward validation and geometry uploads live apart from the optional
// lighting pipeline. A forward-only host need not link every transport pass.
#include "transport.hpp"

namespace engine::gpu {
namespace detail {
// The forward Device draws the stock surface. It keeps glTF anisotropy as the stock brush and a
// clear coat as the stock coat, which follows the base, and refuses the lobes it would drop. See docs/meshes.md#glass-cloth-and-brushed-metal.
void checkForwardLobes(const render::Scene& scene) {
    for (const auto& m : scene.materials) {
        const auto& l = m.lobes;
        const char* field = l.transmission > 0                                        ? "transmission"
                            : l.iris > 0                                               ? "iris"
                            : l.hair > 0                                               ? "hair"
                            : l.ior != 1.5f                                            ? "ior"
                            : l.sheenColour != glm::vec3(0)                            ? "sheenColour"
                            : l.specular != 1 || l.specularColour != glm::vec3(1)      ? "specular"
                            : l.scatter > 0                                            ? "scatter"
                                                                                       : nullptr;
        const auto maps = l.maps();
        for (size_t i = 0; i < maps.size() && !field; ++i)
            if (maps[i] >= 0)
                field = render::MaterialLobes::mapNames[i];
        if (field)
            throw std::invalid_argument("Material '" + m.name + "': the forward Device does not draw MaterialLobes::" +
                                        field + ". Use a Pipeline with Quality::lobes");
    }
}
} // namespace detail

void Device::initMaps([[maybe_unused]] const render::Scene& scene, bool enabled) {
    render::checkPoser(scene, nullptr); // The forward Device has no GPU skinning.
    detail::checkForwardLobes(scene);
    if (!enabled)
        return;
#ifndef ENGINE_MATERIAL_MAPS
    throw std::invalid_argument("Build with ENGINE_MATERIAL_MAPS to enable map replacement");
#else
    mapNormals.reserve(scene.materials.size());
    for (const auto& material : scene.materials)
        mapNormals.push_back(material.normal >= 0);
#endif
}

void Device::prepareMaps(std::span<const MaterialMap> maps) const {
    detail::checkOverrides(maps, mapNormals.size(), [&](unsigned i) { return mapNormals[i]; });
}

namespace detail {
SkinUpload::SkinUpload(const render::Scene& source)
    : scene(source), count(scene.vertices.size()), draws(scene.draws.size()), first(scene.deform.firstVertex),
      draw(scene.deform.firstDraw), revision(scene.deform.revision) {
    if ((first == UINT32_MAX) != (draw == UINT32_MAX) ||
        (first != UINT32_MAX && (first >= count || draw >= scene.draws.size())))
        throw std::invalid_argument("Deformation must describe an existing vertex and draw range");
}
void SkinUpload::rebind() {
    const auto& deform = scene.deform;
    if ((deform.firstVertex == UINT32_MAX) != (deform.firstDraw == UINT32_MAX) ||
        (deform.firstVertex != UINT32_MAX &&
         (deform.firstVertex >= scene.vertices.size() || deform.firstDraw >= scene.draws.size())))
        throw std::invalid_argument("Deformation must describe an existing vertex and draw range");
    if (scene.vertices.size() < count || scene.draws.size() < draws)
        throw std::invalid_argument("A scene can only grow under its device");
    count = scene.vertices.size();
    draws = scene.draws.size();
    first = deform.firstVertex;
    draw = deform.firstDraw;
}
std::span<const std::byte> SkinUpload::changed() const {
    if (count != scene.vertices.size() || draws != scene.draws.size() ||
        first != scene.deform.firstVertex || draw != scene.deform.firstDraw)
        throw std::invalid_argument("Rebuild the device when the vertex range changes");
    if (first == UINT32_MAX || revision == scene.deform.revision)
        return {};
    return std::as_bytes(std::span(scene.vertices).subspan(first));
}
SkinUpload::Ranges SkinUpload::ranges() const {
    Ranges result;
    const auto tail = changed(); // Also enforces the fixed topology.
    if (tail.empty())
        return result;
    const auto whole = [&] {
        result.items[0] = {offset(), tail};
        result.count = 1;
        result.bytes = tail.size();
        return result;
    };
    using History = render::Scene::Deformation;
    const auto& deform = scene.deform;
    // The ring describes the latest revision only when it was the last one recorded.
    if (deform.revision != deform.recorded || deform.revision < revision ||
        deform.revision - revision > uint64_t{History::HISTORY})
        return whole();
    struct Span {
        size_t begin, end;
    };
    std::array<Span, History::HISTORY> spans{};
    size_t n = 0;
    for (uint64_t r = revision + 1, last = deform.revision;; ++r) {
        const auto& change = deform.history[History::index(r)];
        if (change.count == 0 || change.firstVertex < first || change.firstVertex >= count ||
            change.count > count - change.firstVertex)
            return whole(); // Unrecorded, overwritten or invalid history.
        const Span next{change.firstVertex, size_t(change.firstVertex) + change.count};
        size_t at = n++;
        for (; at > 0 && spans[at - 1].begin > next.begin; --at)
            spans[at] = spans[at - 1];
        spans[at] = next;
        if (r == last)
            break;
    }
    size_t merged = 0; // Union overlapping and adjacent ranges.
    for (size_t i = 1; i < n; ++i) {
        if (spans[i].begin <= spans[merged].end)
            spans[merged].end = std::max(spans[merged].end, spans[i].end);
        else
            spans[++merged] = spans[i];
    }
    n = merged + 1;
    while (n > MAX_RANGES) { // Close the smallest gap to bound copy commands.
        size_t best = 0;
        for (size_t i = 1; i + 1 < n; ++i)
            if (spans[i + 1].begin - spans[i].end < spans[best + 1].begin - spans[best].end)
                best = i;
        spans[best].end = spans[best + 1].end;
        std::copy(spans.begin() + best + 2, spans.begin() + n, spans.begin() + best + 1);
        --n;
    }
    for (size_t i = 0; i < n; ++i) {
        const auto vertices =
            std::span(scene.vertices).subspan(spans[i].begin, spans[i].end - spans[i].begin);
        const auto bytes = std::as_bytes(vertices);
        result.items[i] = {spans[i].begin * sizeof(render::Vertex), bytes};
        result.bytes += bytes.size();
    }
    result.count = n;
    // Nearly whole-tail updates (>= 3/4) are cheaper as one copy. No multiplication
    // so 32-bit size_t (wasm) cannot overflow.
    return result.bytes >= tail.size() - tail.size() / 4 ? whole() : result;
}
std::span<const render::Vertex> SkinUpload::bindPose() const {
    if (!changed().empty() || first == UINT32_MAX || count - first > 65535u * 128u)
        throw std::invalid_argument("GPU bends require an immutable deformation range");
    return std::span<const render::Vertex>(scene.vertices).subspan(first);
}
} // namespace detail
} // namespace engine::gpu
