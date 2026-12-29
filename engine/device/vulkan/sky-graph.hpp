// SPDX-License-Identifier: MIT
#pragma once

#include "../sky-graph.hpp"
#include "resources.hpp"

namespace engine::gpu::vk {
// Runs the camera's shared cloud plan. Construct only for a sky using clouds.
// begin() waits on no GPU work. The caller has retired the preceding view.
class SkyGraph final {
  public:
    SkyGraph(Context&, const Config&);
    ~SkyGraph();

    // Given images remain owned by the caller and must be shader-readable
    // when used. Scene depth can arrive between the two runs of a view.
    void give(uint32_t id, VkImageView);
    void begin(std::span<const detail::SkyItem>, const detail::SkyList&);
    // First run the before list, even if it is empty, then the after list
    // when needed. Between calls all generated images can be sampled.
    void run(VkCommandBuffer, std::span<const detail::SkyPass>);
    void submitted() noexcept;
    void abandoned() noexcept;

    [[nodiscard]] VkImageView view(uint32_t id) const;
    [[nodiscard]] const Buffer& buffer(uint32_t id) const;
    [[nodiscard]] uint64_t memory() const;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
