// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../upscaling/cloud-inputs.hpp"

namespace engine::gpu::vk {
class OpenSkyPass;

// One per FSR view. The camera's compositor snapshot is borrowed between
// the reflection comparison and the new opaque snapshot.
class UpscaleAir {
  public:
    UpscaleAir(Context&, const std::filesystem::path&, const Image& snapshot, const Image& motion,
               const Image& masks, VkExtent2D);
    void record(VkCommandBuffer, const OpenSkyPass*, bool reset);
    void submitted() noexcept;
    void reset() noexcept;

  private:
    VkDevice device;
    VkExtent2D extent;
    VkImage snapshot;
    Buffer constants;
    Sampler smooth, wrap;
    SetLayout pictureBindings, maskBindings;
    Layout pictureLayout, maskLayout;
    Pass pass;
    Framebuffer response;
    Program picture, mask;
    Pool descriptors;
    VkDescriptorSet pictureSet{}, maskSet{};
    detail::HighFrame previous{}, pending{};
    bool valid = false, recorded = false, active = false;
};
} // namespace engine::gpu::vk
