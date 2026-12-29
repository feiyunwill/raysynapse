// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../cloud-work.hpp"

namespace engine::gpu::vk {
class SkyGraph;

// Draw a cloud panorama with the sky, or depth-test the current view's
// clouds and lightning after the opaque surfaces supply their depth.
class CloudLayer {
  public:
    CloudLayer(Context&, const Config&, VkRenderPass scenePass, VkDescriptorSetLayout scene,
               VkSampleCountFlagBits, bool reversed, const Buffer& sky, const Buffer& over, VkSampler smooth);
    ~CloudLayer();
    void prepare(const detail::CloudWork&, const SkyGraph&, const Image& colour, const Image& motion,
                 const Image& depth);
    void whole(VkCommandBuffer) const;
    void over(VkCommandBuffer, VkDescriptorSet scene, VkExtent2D viewport, unsigned bolts) const;
    [[nodiscard]] uint64_t memory() const;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
