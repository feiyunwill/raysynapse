// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"

namespace engine::gpu::vk {
// Borrow the context, scene texture set and compatible output pass. A game
// without a HUD never loads its shaders or allocates its GPU resources.
class HudPass {
  public:
    HudPass(Context&, const std::filesystem::path& shaderDirectory, const TextureSet& sceneTextures,
            VkRenderPass pass, bool dual = false, uint32_t subpass = 0);
    ~HudPass();

    // After waiting for the previous submission and before recording the next one.
    // A feed is an unorm view in shader-read layout, in target order.
    void prepare(const Hud&, VkExtent2D extent, std::span<const VkImageView> feeds,
                 std::span<const uint8_t> rendered, float white = 0);
    // Inside the output pass, after setting viewport and scissor. Supply the same HUD.
    void draw(VkCommandBuffer, const Hud&);

  private:
    struct State;
    Context& context;
    std::filesystem::path shaders;
    const TextureSet& textures;
    VkRenderPass pass;
    bool dual;
    uint32_t subpass;
    std::vector<uint8_t> modes;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
