// SPDX-License-Identifier: MIT
#pragma once

#include "effects.hpp"
#include "graphics.hpp"
#include "../passes/focus.hpp"
#include "../transport.hpp"

namespace engine::gpu::rhi {
template<std::size_t> class Lease;
}

namespace engine::gpu::vk {
// Window-only display resources. Render targets keep their SDR format
// and histories while the output encoding changes.
struct HdrOutput {
    Image color;
    Pass pass, overlay;
    Framebuffer frame, over;
    float white{}, headroom{};
    HdrOutput(Context&, VkExtent2D);
};

// A view resolves to linear colour only while it needs a display effect.
// Its exposure and history scale persist across changes to those effects.
class OutputPass {
  public:
    OutputPass(Context&, const Config&, const Quality&, VkDescriptorSetLayout resolveBindings, bool temporal,
               EffectContext* shared); // For the bloom pyramid of Quality::bloomPyramid, or null.
    ~OutputPass();
    float begin(unsigned slot, float hostGain, bool cut, const Effects&);
    std::optional<ExposureReading> reading(unsigned slot);
    void forget(unsigned slot);
    void retainWindow(OutputPass& previous);
    [[nodiscard]] VkRenderPass hudPass() const;
    void enableHdr(const std::filesystem::path&, VkRenderPass);
    bool prepare(unsigned slot, const Effects&, detail::Constants&, const Image& color,
                 const std::array<Image, 2>& history, bool drops, const HdrOutput*,
                 unsigned write, const Image& feedback);
    // Prepare the optional linear foreground target before recording. It
    // is composited after resolve and before the meter and lens effects.
    [[nodiscard]] VkFramebuffer foreground(unsigned slot, VkRenderPass);
    [[nodiscard]] VkRenderPass linearPass() const;
    [[nodiscard]] VkDescriptorSet beginLinear(VkCommandBuffer, unsigned slot, unsigned write);
    void resolve(VkCommandBuffer, unsigned slot, unsigned write, VkDescriptorSet source);
    // Leaves the final display pass open for the caller's HUD.
    void finish(VkCommandBuffer, unsigned slot, unsigned write, const HdrOutput*, rhi::Lease<40>&);
    void submitted(unsigned slot, uint64_t serial);

  private:
    friend class TransportPasses;
    struct Linear {
        const Image* image = nullptr;
        bool focus = false;
    };
    [[nodiscard]] Linear prepared(unsigned slot) const;
    [[nodiscard]] passes::focus::Images defocus(VkCommandBuffer, unsigned slot, unsigned write,
                                                passes::focus::Images, rhi::Lease<40>&);
    void map(VkCommandBuffer, unsigned slot, const HdrOutput*);
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
