// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../terrain-layers.hpp"

namespace engine::gpu::vk {
class Pictures;

// Group 2 has terrain maps at 0..4 and, when requested, the host pictures
// at 5..6. Every material uses one layout even when both programs are visible.
class TerrainLayers {
  public:
    TerrainLayers(Context&, const Pictures*);
    SetLayout layout;
    [[nodiscard]] VkDescriptorSet set(unsigned material) const;
    uint64_t place(unsigned material, unsigned slot, const detail::TerrainPack&);
    uint64_t paint(unsigned slot, uint32_t column, uint32_t row, uint32_t columns, uint32_t rows,
                   std::span<const uint8_t> rgba);
    // Called after the previous submission fence and before the first caster.
    [[nodiscard]] bool pending() const noexcept;
    void upload(VkCommandBuffer);
    void submitted();

  private:
    struct Stroke {
        VkBufferImageCopy copy;
        std::vector<uint8_t> data;
    };
    struct Layers {
        unsigned material = UINT32_MAX;
        std::array<Image, 3> arrays;
        Image weights;
        Buffer placement, transfer;
        Pool pool;
        VkDescriptorSet group{};
        std::vector<Stroke> pending;
    };
    Context& context;
    VkDescriptorSet pictures{};
    render::CompressionSupport compression;
    Layers defaults;
    std::array<Layers, detail::maxTerrainMaterials> slots;
    void bind(Layers&, const detail::TerrainPlacementData&);
};
} // namespace engine::gpu::vk
