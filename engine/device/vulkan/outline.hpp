// SPDX-License-Identifier: MIT
#pragma once

#include "geometry.hpp"
#include "material.hpp"
#include "../passes/output.hpp"

namespace engine::gpu::vk {
// One set of scratch images serves all cameras. Their resolved history
// provides distance to the visible surface at full display resolution.
class OutlinePass {
  public:
    OutlinePass(Context&, const Config&, const Quality&, const Geometry&, VkSampler, VkRenderPass overlay);
    [[nodiscard]] std::uint64_t bytes() const noexcept;
    void enableHdr(const Context&, const std::filesystem::path&, VkRenderPass);
    void prepare(Context&, const detail::OutlineWork&, const detail::Constants&, const Buffer& instances,
                 const Image& history, glm::uvec2 largest, float white);
    template <class Draw>
    void encode(VkCommandBuffer cmd, const detail::OutlineWork& work, const Draw& emit) const {
        const VkExtent2D extent{work.area.z, work.area.w};
        begin(cmd, extent);
        passes::output::marks(work, [&](unsigned stencil, auto draws) {
            vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil);
            emit(draws, markLayout, marks, nullptr);
        });
        vkCmdEndRenderPass(cmd);
        find.encode(cmd, shapes, images.shapeFrame, extent);
        spread.encode(cmd, distances, images.distanceFrame, extent);
    }
    // Inside the display-only overlay pass, before debug shapes and the HUD.
    void draw(VkCommandBuffer, glm::uvec4 area, VkExtent2D outputExtent) const;

  private:
    struct Screen {
        SetLayout bindings;
        Layout layout;
        Program pipeline;
        VkDescriptorSet set{};
        void draw(VkCommandBuffer, VkPipeline alternate = VK_NULL_HANDLE) const;
        void encode(VkCommandBuffer, VkRenderPass, VkFramebuffer, VkExtent2D) const;
    };
    void begin(VkCommandBuffer, VkExtent2D) const;
    void reserve(Context&, glm::uvec2);
    VkSampleCountFlagBits samples;
    VkFormat format;
    Pass marking, shapes, distances;
    Buffer page, frame;
    SetLayout markBindings;
    Layout markLayout;
    MaterialPass marks;
    VkDescriptorSet markSet{};
    Screen find, spread, show;
    Program extended;
    bool high = false;
    struct Images {
        Image marked, found, nearest;
        View depth, stencil;
        Framebuffer markFrame, shapeFrame, distanceFrame;
    } images;
    Pool pool;
};
} // namespace engine::gpu::vk
