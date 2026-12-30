// SPDX-License-Identifier: MIT
#pragma once

#include "context.hpp"
#include "../../render/profile.hpp"
#include <memory>

namespace engine::gpu::vk {
// One query pool per Context flight slot. Its owner waits for the last use of
// the context before destroying the timer, like other resources.
class PassTimer {
  public:
    explicit PassTimer(Context&);
    ~PassTimer();
    PassTimer(const PassTimer&) = delete;
    PassTimer& operator=(const PassTimer&) = delete;

    // Use in place of Context::begin/beginSlot/submit for a camera or composition.
    // Each pass runs until the next marker or submit. Labels are literals.
    [[nodiscard]] VkCommandBuffer begin();
    [[nodiscard]] VkCommandBuffer beginSlot(unsigned slot);
    [[nodiscard]] VkCommandBuffer split(VkCommandBuffer middle) {
        const auto next = context.split(middle);
        if (recording)
            recording = next;
        return next;
    }
    void pass(render::ProfileName name) {
        context.markPass(name.c_str()); // Debug labels work even without timestamp support or a profiler.
        if (recording)
            mark(name.c_str());
    }
    // A non-null image is presented after the last timestamp. Window
    // acquisition and the swapchain blit are outside the measured passes.
    void submit(VkImage display = VK_NULL_HANDLE, VkExtent2D extent = {});

  private:
    struct Queries;
    Context& context;
    std::unique_ptr<Queries> queries;
    VkCommandBuffer recording{};
    unsigned active = 0;
    bool supported = true;

    void create();
    void start(VkCommandBuffer cmd, unsigned slot);
    void mark(const char* name);
};
} // namespace engine::gpu::vk
