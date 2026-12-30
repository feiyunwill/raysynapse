// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../pipeline.hpp"
#include "../scatter.hpp"
#include <optional>

namespace engine::gpu::vk {
// Draw opaque scattering surfaces into the camera while retaining their
// diffuse illumination, pigment and per-sample coverage for the blur.
class ScatterPass {
  public:
    ScatterPass(Context&, const Config&, const Quality&, VkFormat depth);
    Pass surfaces;

    class Camera {
      public:
        Camera(Context&, const ScatterPass&, const Image& color, const Image& motion, const Image& depth);
        void prepare(std::span<const glm::vec3> profiles, const glm::mat4& vp, VkExtent2D viewport);
        void check(const Image& color, const Image& motion, const Image& depth) const;
        void begin(const ScatterPass&, VkCommandBuffer) const;
        // End the surface pass and return the camera images ready for
        // sampling, including the contribution from both blur axes.
        void finish(const ScatterPass&, VkCommandBuffer) const;
        [[nodiscard]] uint64_t bytes() const noexcept { return cost; }

      private:
        struct Level {
            View image;
            Framebuffer target;
            VkDescriptorSet set{};
            VkExtent2D extent{};
        };
        uint64_t cost{};
        VkExtent2D area{};
        passes::scatter::Camera bound{};
        std::array<VkImageView, 3> views{};
        std::optional<passes::scatter::Schedule> schedule;
        detail::ScatterFrame frame;
        Buffer constants;
        Image lit, pigment;
        std::array<Image, 2> light;
        std::array<std::vector<Level>, 2> levels;
        Framebuffer separate, camera;
        Pool pool;
        VkDescriptorSet add{};
    };

  private:
    struct Step {
        SetLayout bindings;
        Layout layout;
        Program pipeline;
    };
    VkSampleCountFlagBits samples;
    Sampler linear;
    Pass blur, combine;
    std::array<Step, passes::scatter::programs.size()> steps;
};
} // namespace engine::gpu::vk
