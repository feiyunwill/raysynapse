// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "pictures.hpp"
#include "terrain.hpp"
#include "deform.hpp"
#include "../transport.hpp"
#include "../map-set.hpp"

namespace engine::gpu::vk {
class LobeMaps;
struct Geometry {
    Context& owner;
    detail::SkinUpload skin;
    std::unique_ptr<Deform> deformation;
    std::vector<render::Draw> draws;
    std::vector<render::MaterialMaps> maps;
    std::vector<uint8_t> twoSided;
    const render::Scene& source; // Pipeline material routing can change between draws.
    std::shared_ptr<Pictures> pictures;
    std::shared_ptr<TerrainLayers> terrain;
    std::shared_ptr<LobeMaps> lobes;
    Buffer vertices, indices, instances, baked, lamps;
    size_t vertexBytes{}, indexBytes{}, bakedBytes{}, lampBytes{};
    TextureSet textures;
    SetLayout materials;
    struct Bindings {
        TextureSet overlays;
        Pool pool;
        std::vector<VkDescriptorSet> sets;
    };
    Bindings original, edited;
    bool runs = false, useEdited = true;
    const std::vector<VkDescriptorSet>& current() const {
        return useEdited && !edited.sets.empty() ? edited.sets : original.sets;
    }

    Geometry(Context& context, render::Scene& scene, const Config& config, const Quality* quality = nullptr);
    Geometry(Context& context, render::Scene& scene, const Geometry* previous);
    // Material descriptors are immutable for the life of a submission. Changing
    // a map builds a complete replacement before the old sets are retired.
    Bindings bind(Context&, const detail::MapSet* plan, const Config&,
                  std::span<const VkImageView> monitors = {}) const;
    void upload(std::span<const render::Instance> values);
    void use(VkCommandBuffer) const;
    void bindLight(VkCommandBuffer) const;
};
// Construct all replacement bindings first. The live buffers do not change
// until the pass owner has also accepted the updated material table.
class SceneUpdate {
    Context& context;
    Geometry& old;
    Buffer uploads;
    bool skinEdited{};
    std::vector<VkBufferCopy> vertexCopies, indexCopies, bakedCopies, lampCopies;

  public:
    std::unique_ptr<Geometry> next;
    SceneStorage storage;
    SceneUpdate(Context&, Geometry&, render::Scene&, const render::SceneEdit&, const Quality&, const Config&);
    void commit();
};
} // namespace engine::gpu::vk
