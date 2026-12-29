// SPDX-License-Identifier: MIT
#pragma once

#include "context.hpp"
#include "../../render/profile.hpp"
#include <memory>

namespace engine::gpu::vk {
// One query pool for Context's one in-flight submission. Its owner waits for
// the last use of the context before destroying the timer, like other resources.
class PassTimer {
  public:
    explicit PassTimer(Context&);
    ~PassTimer();
    PassTimer(const PassTimer&) = delete;
    PassTimer& operator=(const PassTimer&) = delete;

    // Use in place of Context::begin/submit for a camera or a composition.
    // Each pass runs until the next marker or submit. Labels are literals.
    [[nodiscard]] VkCommandBuffer begin();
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
    bool supported = true;

    void create();
    void mark(const char* name);
};
} // namespace engine::gpu::vk
