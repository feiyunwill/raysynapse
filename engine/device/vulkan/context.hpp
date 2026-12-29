// SPDX-License-Identifier: MIT
#pragma once

#include "ray-device.hpp"
#include "diagnostics.hpp"
#include "../../render/memory.hpp"
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan.h>

namespace engine::gpu {
struct Config;
enum class Hdr;
struct Output;
struct OutputState;

namespace vk {
class PipelineCache;
class OutOfMemory final : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(VkResult result, const char* action, const char* adapter,
                       const Diagnostics* diagnostics = nullptr);
inline void check(VkResult result, const char* action) {
    if (result != VK_SUCCESS)
        fail(result, action, "");
}

// Surface format changes must be handled before the next batch records a
// view. Ordinary out-of-date and minimized swapchains can retry independently.
class OutputCheck {
  public:
    void rebuilt(bool compatible) noexcept { lost = !compatible; }
    void applied() noexcept {
        lost = false;
        checks = 0;
    }
    [[nodiscard]] bool due(Hdr mode, bool window) noexcept;
    [[nodiscard]] static const char* unavailable(Hdr mode);

  private:
    bool lost = false;
    unsigned checks = 0;
};

// One recording and one submission at a time. A new recording waits for the
// preceding submission. Wait explicitly before reusing its resources on the CPU.
class Context final {
  public:
    explicit Context(const Config& config, bool requestRays = false);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    // Counts Vulkan memory allocations, including alignment and dedicated allocations.
    // The WSI driver owns its swapchain images.
    std::optional<render::detail::MemoryBook> memory;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceFeatures features{}; // Exactly the features enabled at device creation.
    RayDevice rays;
    bool rayQueries = false;
    bool memoryBudget = false;
    bool splitLamps = false; // Geometry selects the layout before compiling any mesh pipelines.
    OutputCheck outputCheck;
    [[nodiscard]] std::optional<uint64_t> headroom() const noexcept;
    std::uint64_t presented = 0; // Images accepted by vkQueuePresentKHR, excluding skipped and out-of-date frames.

    [[nodiscard]] VkPipelineCache pipelineCache() const noexcept;
    [[nodiscard]] VkInstance instanceHandle() const noexcept { return instance; }
    [[nodiscard]] bool dynamicStride() const noexcept;
    void bindVertex(VkCommandBuffer cmd, uint32_t slot, VkBuffer buffer, VkDeviceSize offset,
                    VkDeviceSize stride) const;
    [[nodiscard]] VkCommandBuffer begin();
    void markPass(const char* name) {
        if (diagnostics && recording)
            diagnostics->pass(commands, name);
    }
    void describe(LostDevice& loss) const {
        if (diagnostics)
            diagnostics->describe(loss);
    }
    // Record a blit from the selected output in TRANSFER_SRC_OPTIMAL. Source
    // and swapchain encoding agree (RGBA8 display values or linear FP16 scRGB).
    // submit() queues presentation. Offscreen does nothing.
    void present(VkImage src, VkExtent2D extent);
    void submit();
    [[nodiscard]] bool finished() const;
    void wait();
    void resize(std::uint32_t width, std::uint32_t height);
    [[nodiscard]] OutputState evaluate(const Output& request);

  private:
    void createInstance(const Config& config);
    void createDevice(const Config& config);
    bool rebuild();
    void releaseSwapchain() noexcept;
    void release() noexcept;
    void verify(VkResult result, const char* action) const {
        if (result != VK_SUCCESS)
            fail(result, action, properties.deviceName, diagnostics.get());
    }

    std::unique_ptr<PipelineCache> pipelines;
    std::unique_ptr<Diagnostics> diagnostics;
#ifdef VK_EXT_extended_dynamic_state
    PFN_vkCmdBindVertexBuffers2EXT bindVertices{};
#endif
    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    void (*destroySurface)(VkInstance, VkSurfaceKHR) noexcept = nullptr;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence completed = VK_NULL_HANDLE;
    bool pending = false;
    bool recording = false;

    struct Monitor;
    std::unique_ptr<Monitor> monitor;
    bool colorSpaces = false, scRgb = false;
    VkExtent2D requested{}, drawable{};
    bool vsync = true, dirty = false;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> images;
    VkSemaphore available = VK_NULL_HANDLE;
    // A submission fence does not cover the presentation engine. Only when
    // acquired again is an image's presentation semaphore safe to signal again.
    std::vector<VkSemaphore> ready;
    std::uint32_t acquired = UINT32_MAX;
};
} // namespace vk
} // namespace engine::gpu
