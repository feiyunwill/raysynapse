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
    // Material edits can change the texture packing without changing shader names.
    struct LobeSides {
        Sides independent, packed;
    };
    std::vector<LobeSides> lobes;
    VkPipelineLayout lobeLayout{};
    Program& operator[](size_t i) { return stock[i]; }
    void build(VkDevice, Graphics, const Quality&, const std::filesystem::path&, const char* stage,
               const std::string& fragment, VkPipelineLayout lobeLayout = VK_NULL_HANDLE);
    // Keep indirect geometry on the exact same host, caster and map variants.
    [[nodiscard]] bool usesLobes(const render::Material&) const;
    static std::string lobeCamera(const std::string& air, const std::string& prefix, bool packed, bool pages);
    void bind(VkCommandBuffer, VkPipelineLayout, const Geometry&, unsigned material,
              bool enableLobes = false) const;
};
Layout materialLayout(VkDevice, VkDescriptorSetLayout, const Geometry&);
} // namespace engine::gpu::vk
