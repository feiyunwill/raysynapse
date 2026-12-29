// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "../hidden.hpp"

namespace engine::gpu::vk {
// Single-submission device. Share the temporary depth pyramid and command
// buffers between views, but never share their guesses or statistics.
class Visibility {
    struct State;
    std::unique_ptr<State> state;

  public:
    Visibility(Context&, const Config&, VkSampleCountFlagBits);
    ~Visibility();
    void prepare(hidden::Plan&, unsigned view, const glm::mat4& vp, VkExtent2D, bool reverse, const Image&);
    void draw(VkCommandBuffer, hidden::Plan&, VkBuffer numbers, unsigned id, unsigned first, unsigned count,
              unsigned copies);
    void encode(VkCommandBuffer);
    void close(const hidden::Plan&);
    void submitted();
    [[nodiscard]] std::span<const unsigned> counts(unsigned view);
    [[nodiscard]] uint64_t bytes() const noexcept;
};
} // namespace engine::gpu::vk
