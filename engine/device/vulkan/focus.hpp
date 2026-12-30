// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../passes/focus-graph.hpp"
#include <memory>

namespace engine::gpu::vk {
// Half-resolution near/far layers over the finished linear image. Its
// luminance in alpha remains available to the automatic exposure meter.
class Focus {
    struct Programs;
    std::unique_ptr<Programs> programs;

  public:
    Focus(const Context&, const std::filesystem::path& shaderDirectory);
    ~Focus();
    Focus(Focus&&) noexcept;
    Focus& operator=(Focus&&) noexcept;

    class Camera {
        struct State;
        std::unique_ptr<State> state;

      public:
        Camera(Context&, const Focus&, const Image& picture, const std::array<Image, 2>& history);
        Camera(Context&, const Focus&, const Image& picture, const std::array<Image, 2>& history, unsigned view);
        ~Camera();
        Camera(Camera&&) noexcept;
        void prepare(const detail::FocusFrame&, VkDevice, unsigned write, const Image& feedback);
        [[nodiscard]] passes::focus::Images inputs() const;
        [[nodiscard]] passes::focus::Images encode(VkCommandBuffer, unsigned write, passes::focus::Images,
                                                   passes::focus::Lease&) const;
    };
};
} // namespace engine::gpu::vk
