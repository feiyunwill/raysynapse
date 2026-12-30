// SPDX-License-Identifier: MIT
#include "stream.hpp"
#include <algorithm>

namespace engine::gpu::passes::stream {
namespace {
// Copy overlapping or adjacent bytes just once. Holes, including appended
// elements not listed in this edit, stay untouched on the device.
std::uint64_t normalize(std::span<const Edit::Range> changes, std::size_t elements,
                        std::vector<Edit::Range>& rows) {
    rows.reserve(changes.size());
    for (auto r : changes) {
        if (r.first > elements || r.count > elements - r.first)
            throw std::invalid_argument("Edited vertices or indices are outside the scene");
        if (r.count)
            rows.push_back(r);
    }
    std::ranges::sort(rows, {}, &Edit::Range::first);
    std::size_t used = 0;
    for (const auto next : rows) {
        if (used && rows[used - 1].first + rows[used - 1].count >= next.first) {
            auto& prev = rows[used - 1];
            prev.count = std::max(prev.count, next.first + next.count - prev.first);
        } else
            rows[used++] = next;
    }
    rows.resize(used);
    std::uint64_t count = 0;
    for (const auto r : rows)
        count += r.count;
    return count;
}
} // namespace

Growth growth(std::uint64_t used, std::uint64_t needed, std::uint64_t capacity) {
    if (used > capacity || used > needed)
        throw std::invalid_argument("Invalid resident scene buffer extent");
    return {needed > capacity, needed > capacity ? used : 0};
}

Edit::Edit(const render::Scene& scene, const render::SceneEdit& change, Resident before)
    : textures(scene.textures.size()) {
    const auto v = scene.vertices.size(), i = scene.indices.size();
    if (v < before.vertices || i < before.indices || scene.draws.size() < before.draws ||
        scene.materials.size() < before.materials || textures < before.textures)
        throw std::invalid_argument("A scene can only grow under its device");
    if (change.levelsOnly && (v != before.vertices || i != before.indices || scene.draws.size() != before.draws ||
                              scene.materials.size() != before.materials || !change.vertices.empty() ||
                              !change.indices.empty() || !change.draws.empty()))
        throw std::invalid_argument("SceneEdit::levelsOnly takes images alone");
    if (v > UINT32_MAX || i > UINT32_MAX || scene.draws.size() > UINT32_MAX ||
        scene.materials.size() > UINT32_MAX || textures > UINT32_MAX)
        throw std::length_error("Scene exceeds 32-bit geometry or texture indices");

    vertexBytes = std::uint64_t(v) * sizeof(render::Vertex);
    indexBytes = std::uint64_t(i) * sizeof(std::uint32_t);
    vertexRows = normalize(change.vertices, v, vertices);
    indexRows = normalize(change.indices, i, indices);

    // Prior rows remain valid as vertices only grow. Screen the changed
    // prefix and appended suffix once each, including unlisted new indices.
    const auto checkIndices = [&](std::size_t start, std::size_t end) {
        for (auto n = start; n < end; ++n)
            if (scene.indices[n] >= v)
                throw std::invalid_argument("Scene index references a missing vertex");
    };
    for (const auto r : indices)
        checkIndices(r.first, std::min(before.indices, std::size_t(r.first) + r.count));
    checkIndices(before.indices, i);

    if (change.textures.empty() && textures == before.textures)
        return;
    touched.resize(textures);
    for (const auto id : change.textures) {
        if (id >= textures || touched[id])
            throw std::invalid_argument("List each edited texture once");
        touched[id] = 1;
    }
    for (auto id = before.textures; id < textures; ++id)
        if (!touched[id])
            throw std::invalid_argument("List every appended texture");
}

bool Edit::replaced(unsigned texture) const {
    if (texture >= textures)
        throw std::invalid_argument("Invalid material texture");
    return !touched.empty() && touched[texture];
}

} // namespace engine::gpu::passes::stream
