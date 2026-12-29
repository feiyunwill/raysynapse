// SPDX-License-Identifier: MIT
#pragma once

#include "../debug-draw.hpp"
#include "graphics.hpp"

namespace engine::gpu::vk {
// Draw into display colour after the resolve has finished writing the distance
// in history.a. The caller can draw its HUD in the same pass.
class DebugPass {
  public:
    DebugPass(Context&, const std::filesystem::path& directory, VkRenderPass overlay);
    void enableHdr(const Context&, const std::filesystem::path&, VkRenderPass);
    void prepare(Context&, const detail::DebugWork&, VkImageView history, float white);
    void draw(VkCommandBuffer) const;

  private:
    SetLayout bindings;
    Layout layout;
    Program build(const Context&, const std::filesystem::path&, VkRenderPass) const;
    Program program, extended;
    bool high = false;
    Buffer frame, records;
    Pool pool;
    VkDescriptorSet set{};
    uint32_t count{};
};
} // namespace engine::gpu::vk
