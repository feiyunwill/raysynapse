// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "../pipeline.hpp"

namespace engine::gpu::vk {
struct Geometry;
struct MaterialPass {
    using Sides = std::array<Program, 2>;
    Sides stock;
    std::vector<Sides> hosts;
    Program& operator[](size_t i) { return stock[i]; }
    void build(VkDevice, Graphics, const Quality&, const std::filesystem::path&, const char* stage,
               const std::string& fragment);
    void bind(VkCommandBuffer, VkPipelineLayout, const Geometry&, unsigned material) const;
};
Layout materialLayout(VkDevice, VkDescriptorSetLayout, const Geometry&);
} // namespace engine::gpu::vk
