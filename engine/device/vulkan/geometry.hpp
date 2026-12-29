// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "deform.hpp"
#include "../transport.hpp"
#include "../map-set.hpp"

namespace engine::gpu::vk {
struct Geometry {
    detail::SkinUpload skin;
    std::unique_ptr<Deform> deformation;
    std::vector<render::Draw> draws;
    std::vector<render::MaterialMaps> maps;
    std::vector<uint8_t> twoSided;
    Buffer vertices, indices, instances;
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

    Geometry(Context& context, render::Scene& scene, const Config& config);
    // Material descriptors are immutable for the life of a submission. Changing
    // a map builds a complete replacement before the old sets are retired.
    Bindings bind(Context&, const detail::MapSet* plan, const Config&,
                  std::span<const VkImageView> monitors = {}) const;
    void upload(std::span<const render::Instance> values);
    void use(VkCommandBuffer) const;
};
} // namespace engine::gpu::vk
