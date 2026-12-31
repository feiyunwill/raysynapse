// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "../hidden.hpp"

namespace engine::gpu::vk {
// Bounded multi-flight visibility pass. Share the GPU-only depth pyramid and
// scratch buffers across flights via queue barriers; keep host-mapped buffers,
// descriptor sets and per-view statistics isolated per flight slot.
class Visibility {
    struct State;
    std::unique_ptr<State> state;

  public:
    Visibility(Context&, const Config&, VkSampleCountFlagBits);
    ~Visibility();
    // Without memory for the lists the plan is empty, so that every object draws.
    [[nodiscard]] bool prepare(hidden::Plan&, unsigned view, const glm::mat4& vp, VkExtent2D, bool reverse,
                               const Image&, unsigned flight = 0);
    [[nodiscard]] const char* waits() noexcept;
    void edited() noexcept;
    void draw(VkCommandBuffer, hidden::Plan&, VkBuffer numbers, unsigned id, unsigned first, unsigned count,
              unsigned copies, DrawBindings* bound = nullptr);
    void encode(VkCommandBuffer);
    void close(const hidden::Plan&);
    void submitted(uint64_t serial);
    [[nodiscard]] std::span<const unsigned> counts(unsigned view);
    [[nodiscard]] uint64_t bytes() const noexcept;
    [[nodiscard]] uint64_t extraBytes() const noexcept;
};
} // namespace engine::gpu::vk
