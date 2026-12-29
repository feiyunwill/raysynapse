// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../focus.hpp"

namespace engine::gpu::vk {
// Half-resolution near/far layers over the finished linear image. Its
// luminance in alpha remains available to the automatic exposure meter.
class Focus {
    struct Kernel {
        SetLayout bindings;
        Layout layout;
        Program pipeline;
    };
    Kernel half, level, tiles, spread, gather;
    Sampler edges;
    Pass composite;
    SetLayout bindings;
    Layout layout;
    Program draw;

  public:
    Focus(const Context&, const std::filesystem::path& shaderDirectory);
    class Camera {
        const Focus& focus;
        Buffer uniforms;
        std::array<Image, detail::focusLevels> levels;
        Image ranges, reach, shares, behind, front;
        Framebuffer target;
        Pool pool;
        std::array<VkDescriptorSet, 2> halves{}, outputs{};
        std::array<VkDescriptorSet, detail::focusLevels - 1> reductions{};
        VkDescriptorSet tiles{}, spread{}, gather{};
        VkExtent2D extent{};

      public:
        Camera(Context&, const Focus&, const Image& picture, const std::array<Image, 2>& history);
        void prepare(const detail::FocusFrame&, VkDevice, unsigned write, VkImageView feedback);
        void encode(VkCommandBuffer, unsigned write) const;
    };
};
} // namespace engine::gpu::vk
