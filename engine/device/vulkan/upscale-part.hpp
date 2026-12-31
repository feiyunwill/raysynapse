// SPDX-License-Identifier: MIT
#pragma once

#include "material.hpp"
#include "upscaling.hpp"
#include "../transport.hpp"

namespace engine::gpu::vk {
class OpenSkyPass;
struct UpscaleFrame {
    bool fsr{}; // Otherwise the spatial filter.
    float bias{};
    unsigned phase{};
    glm::vec2 clipPlanes{};
};

// The optional cameras keep the ordinary vertex program and descriptor layout.
// Only blended draws write reactive/coverage values to the third attachment.
struct UpscaleCamera {
    Pass pass, keep;
    MaterialPass solids, blends, emitters, holes, scatter;
    bool openSky{};
    std::optional<MaterialPass> pointSolids;
    UpscaleCamera(Context&, const std::filesystem::path&, const Quality&, Graphics base,
                  const std::string& vertex, const std::string& pixel, const std::string& host,
                  VkRenderPass depth, VkPipelineLayout lobeLayout, VkRenderPass scatterPass);
};

class UpscalePart {
  public:
    using Extent = upscaling::Extent;
    UpscalePart(Context&, const std::filesystem::path&, const Buffer& frame, const Image& color,
                const Image& motion, const Image& depth, VkRenderPass direct, VkRenderPass linear,
                const UpscaleCamera*, Extent render, Extent displaySize, UpscaleFormatTier, bool snapshot);
    ~UpscalePart();
    [[nodiscard]] bool matches(Extent render, Extent displaySize, UpscaleFormatTier,
                               bool snapshot) const noexcept;
    [[nodiscard]] VkExtent2D viewport() const noexcept;
    [[nodiscard]] bool active() const noexcept;
    [[nodiscard]] uint64_t bytes() const noexcept;
    // The mask persists across translucent passes. One render-grid snapshot
    // serves reflections, clouds and finally the opaque camera in that order.
    void masks(VkCommandBuffer, VkImageView reflected, bool reuse) const;
    void clouds(VkCommandBuffer, const OpenSkyPass*, bool reset);
    void snapshot(VkCommandBuffer) const;
    void beginMasks(VkCommandBuffer, bool resume = false) const;
    void composite(VkCommandBuffer) const;
    void save(VkCommandBuffer, VkImageView reflected) const;
    [[nodiscard]] VkImageView previous() const noexcept;
    // The FSR result carries physical axial depth in alpha at display size.
    [[nodiscard]] const Image& feedback() const noexcept;
    void encode(VkCommandBuffer, const UpscaleFrame&, const detail::Constants&, const render::Perspective&,
                bool reversed, bool reset);
    // In the ordinary direct or linear resolve pass. Linear borrows the previous exposure.
    void finish(VkCommandBuffer, VkDescriptorSet exposure = VK_NULL_HANDLE) const;
    void submitted() noexcept;
    void reset() noexcept;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
