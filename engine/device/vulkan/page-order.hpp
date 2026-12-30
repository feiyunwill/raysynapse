// SPDX-License-Identifier: MIT
#pragma once

#include "../../render/scene.hpp"
#include <algorithm>
#include <span>
#include <vector>

namespace engine::gpu::vk {
// A single shadow layer retains the largest surviving depth. Neither alpha
// rejection nor the winning depth depends on the order of the casters.
// Keep the original draw IDs and group only within one clear or load.
class PageOrder {
    struct Key {
        unsigned program, material, position;
        auto operator<=>(const Key&) const = default;
    };
    std::vector<Key> keys;
    std::vector<unsigned> ordered;

  public:
    std::span<const unsigned> group(std::span<const unsigned> ids, std::span<const render::Draw> draws,
                                    std::span<const render::Material> materials, bool lobes) {
        if (ids.size() < 32 || ids.size() > 65536)
            return ids;
        keys.clear();
        keys.reserve(ids.size());
        for (auto id : ids) {
            if (id >= draws.size() || draws[id].material >= materials.size())
                return ids; // Let the ordinary checked encoder report the bad ID.
            const auto index = draws[id].material;
            const auto& m = materials[index];
            // This key is only a sorting hint. The normal material router
            // still selects the exact host, texture and lobe pipeline.
            const unsigned shader = unsigned(m.shader) + 1u;
            const unsigned group = shader * 4u + 2u * (lobes && m.lobes.active()) + m.doubleSided;
            keys.push_back({group, index, unsigned(keys.size())});
        }
        std::sort(keys.begin(), keys.end());
        ordered.resize(ids.size());
        for (size_t i = 0; i < keys.size(); ++i)
            ordered[i] = ids[keys[i].position];
        return ordered;
    }
};
} // namespace engine::gpu::vk
