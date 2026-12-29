// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../transport.hpp"

namespace engine::gpu::vk {
// Capture the front surfaces into the ordinary scene attachments. Trace against
// the previous resolved colour and distance before lighting the current view.
class ReflectionPass {
  public:
    static constexpr unsigned flights = Context::maxFlights;
    ReflectionPass(Context&, const Config&, const Quality&, VkSampler clamp, VkImageView empty,
                   VkDescriptorSetLayout sceneBindings, std::span<const VkDescriptorSet, flights> scenes,
                   std::span<const Slot> slots, VkRenderPass, VkFormat depthType,
                   VkImageUsageFlags depthUsage);
    std::array<VkDescriptorSet, flights> surfaceSets{}, mirrorSets{};
    [[nodiscard]] VkDeviceSize mirrorBytes(unsigned width, unsigned height) const noexcept;

    class Camera {
      public:
        Camera(Context&, const ReflectionPass&, const Image& surface, const Image& position,
               const std::array<Image, 2>& history, bool reserveMirror);
        ~Camera();
        [[nodiscard]] bool hasMirror() const noexcept { return bool(mirror); }
        bool prepare(ReflectionPass&, const render::Perspective&, const Effects&, detail::Constants&,
                     bool cut, bool accumulating, VkExtent2D viewport, unsigned write, const detail::Mirror&,
                     VkImageView history, VkDescriptorSet sceneSet, unsigned flight = 0);
        [[nodiscard]] VkImageView reflected() const noexcept { return result.view; }
        [[nodiscard]] bool reusesHistory() const noexcept { return usable; }
        void beginMirror(const ReflectionPass&, VkCommandBuffer, const detail::Mirror&) const;
        void encode(const ReflectionPass&, VkCommandBuffer, unsigned write, VkExtent2D viewport) const;
        void submitted() noexcept;

      private:
        struct Pyramid;
        struct VirtualView;
        Image result;
        Buffer tiles, arguments;
        std::unique_ptr<Pyramid> previous;
        std::unique_ptr<VirtualView> mirror;
        VkImageView fallback{};
        Pool pool;
        VkDescriptorSet request{};
        std::array<VkDescriptorSet, 2> trace{};
        detail::ReflectionSource source, pending;
        uint32_t frame = 0, pendingFrame = 0;
        bool usable = false;
    };

  private:
    VkDevice device;
    VkSampler linear;
    VkImageView blank;
    VkRenderPass scenePass;
    VkFormat depthFormat;
    VkSampleCountFlagBits samples;
    VkImageUsageFlags depthUsage;
    bool reversed, mirrored;
    std::array<Buffer, flights> surfaceFrame, constants, mirrorFrame;
    Pool pool;
    std::array<std::vector<VkCopyDescriptorSet>, flights> copies;
    SetLayout pyramidBindings, traceBindings, arguments, historyBindings;
    Layout pyramidLayout, traceLayout, tileLayout, historyLayout;
    Program first, reduce, reset, classify, trace, resolve;
};
} // namespace engine::gpu::vk
