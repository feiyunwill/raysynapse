// SPDX-License-Identifier: MIT
#pragma once

#include "../upscaling/fsr31.hpp"
#include "../upscaling/plan.hpp"
#include "graphics.hpp"
#include <memory>

namespace engine::gpu::vk {
// One camera's FSR 3.1 history. As with other Vulkan passes the caller waits
// for the previous submission before replacing resources or preparing a frame.
class Fsr31 {
  public:
    Fsr31(Context&, const std::filesystem::path& shaderDirectory, UpscaleFormatTier);
    ~Fsr31();
    [[nodiscard]] static UpscaleFormatTier supported(const Context&) noexcept;
    [[nodiscard]] static upscaling::Limits limits(const Context&) noexcept;
    void prepare(VkExtent2D render, VkExtent2D display);
    // All four inputs arrive in SHADER_READ_ONLY_OPTIMAL. Result is discarded,
    // written as a storage image and returned in SHADER_READ_ONLY_OPTIMAL.
    void bindInputs(const Image& color, const Image& depth, const Image& motion, const Image& masks,
                    const Image& result);
    void encode(VkCommandBuffer, upscaling::fsr31::Constants);
    // Advance only after successful queue submission. An abandoned recording
    // can simply be retried, with the last submitted frame still current.
    void submitted() noexcept;
    void reset() noexcept;
    [[nodiscard]] std::uint64_t bytes() const noexcept;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
