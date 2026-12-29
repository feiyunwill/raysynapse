// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../transport.hpp"

namespace engine::gpu::vk {
// The camera consumes its previous filtered field. Once the scene has
// produced depth and velocity, compute the field for its next frame.
class Occlusion {
    SetLayout bindings;
    Layout layout;
    Sampler nearest;
    Program horizon, traced, filter;
    Buffer empty;

  public:
    Occlusion(Context&, const Config&, unsigned samples, bool grid);
    class Camera {
        detail::OcclusionTrack track;
        detail::OcclusionStep step;
        AmbientOcclusion settings;
        Buffer uniforms, scratch;
        std::array<Buffer, 2> fields;
        Pool pool;
        std::array<VkDescriptorSet, 2> sets{};

      public:
        void prepare(const Occlusion&, Context&, const render::FrameView&, detail::Constants&, const Effects&,
                     bool cut, bool reverse, const Image& depth, const Image& motion, VkDescriptorSet scene,
                     const Buffer* probes, bool lampMoved);
        void encode(const Occlusion&, VkCommandBuffer, VkExtent2D);
        void submitted(VkExtent2D);
    };
};

// Contact marches consume a current depth prepass. A view's light list and
// its packed sun and lamp coverage share the scene shader's storage binding.
class Contacts {
    static constexpr unsigned capacity = 1u + detail::contactSlots;
    VkDevice device;
    SetLayout bindings;
    Layout layout;
    Program clear, march;
    Buffer uniforms;
    Pool pool;
    std::array<VkDescriptorSet, capacity> sets{};
    VkDeviceSize stride;
    detail::ContactPlan plan{};
    bool active = false;

  public:
    Pass depthPass;
    Contacts(Context&, const Config&, VkFormat depth, VkSampleCountFlagBits samples);
    VkDeviceSize prepare(const Effects&, detail::Constants&, VkExtent2D, bool reverse,
                         std::span<const uint32_t> lights, std::span<const uint32_t> pages, unsigned first,
                         VkDeviceSize limit);
    void bind(const Image& depth, const Buffer& lights);
    [[nodiscard]] bool enabled() const { return active; }
    [[nodiscard]] unsigned lamps() const { return plan.count - unsigned(plan.sun); }
    void begin(VkCommandBuffer, VkFramebuffer, VkExtent2D, bool reverse) const;
    void encode(VkCommandBuffer, const Image& depth) const;
};
} // namespace engine::gpu::vk
