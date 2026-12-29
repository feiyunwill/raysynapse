// SPDX-License-Identifier: MIT
#pragma once
#include "weather-pass.hpp"

namespace engine::gpu::vk {
class WeatherDrops {
  public:
    WeatherDrops(Context&, const Config&, const Buffer& frame, const Image& normals, const Pages*);
    void replacePages(const Pages&);
    void prepare(Context&, const detail::DropPlan&, const Buffer& lights, const Buffer& air,
                 const Image& history);
    void encode(VkCommandBuffer, VkFramebuffer, const Buffer* shares) const;
    [[nodiscard]] uint64_t memory() const noexcept;
    Pass overlay;

  private:
    struct Kernel {
        SetLayout bindings;
        Layout layout;
        Program pipeline;
        VkDescriptorSet set{};
    };
    Kernel behind, drops, distant;
    SetLayout bindings;
    Layout layout;
    Program veil, paint;
    Sampler linear;
    Pool pool;
    VkDescriptorSet set{};
    Buffer constants, falling, background, corners;
    Image shine;
    VkExtent2D extent{};
    unsigned count{};
};
} // namespace engine::gpu::vk
