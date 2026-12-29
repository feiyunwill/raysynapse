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
    void prepare(Context&, const detail::DebugWork&, VkImageView history);
    void draw(VkCommandBuffer) const;

  private:
    SetLayout bindings;
    Layout layout;
    Program program;
    Buffer frame, records;
    Pool pool;
    VkDescriptorSet set{};
    uint32_t count{};
};
} // namespace engine::gpu::vk
