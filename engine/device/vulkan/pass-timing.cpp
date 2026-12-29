// SPDX-License-Identifier: MIT
#include "pass-timing.hpp"
#include "graphics.hpp"
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace engine::gpu::vk {
struct PassTimer::Queries {
    static constexpr uint32_t capacity = 256;
    Owner<VkQueryPool, vkDestroyQueryPool> pool;
    std::array<render::ProfileSpan, capacity> spans{};
    double period{}; // Nanoseconds per device tick.
    uint64_t mask{}, ticket{};
    int64_t sent{};
    uint32_t count{};
    bool pending = false;

    void collect(VkDevice device, render::Profiler& profiler) {
        // Context::begin already waited for this submission. Never request a
        // blocking read, and never publish a partially available result.
        std::array<uint64_t, capacity + 1> ticks;
        const auto status = vkGetQueryPoolResults(device, pool, 0, count + 1, sizeof(ticks), ticks.data(),
                                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (status == VK_NOT_READY)
            return;
        check(status, "Read Vulkan pass timestamps");

        // Vulkan 1.1 does not guarantee a common origin across submissions.
        // Anchor this submission to its CPU send time for the timeline. Only
        // intervals between markers on the same queue are GPU measurements.
        const auto now = render::detail::profileNow();
        const double window = double(now) - double(sent);
        if (window <= 0 || window >= (double(mask) + 1) * period)
            return; // Cannot distinguish more than one full counter period.
        int64_t begin = sent;
        for (uint32_t i = 0; i < count; ++i) {
            // Subtract before scaling to retain precision and handle a wrap.
            const double elapsed = double((ticks[i + 1] - ticks[0]) & mask) * period;
            if (elapsed > window + period || elapsed >= double(INT64_MAX) - double(sent))
                return;
            const int64_t end = sent + std::llround(elapsed);
            if (end < begin)
                return;
            spans[i].begin = begin;
            spans[i].end = end;
            begin = end;
        }
        if (begin > sent)
            profiler.addPasses(ticket, {spans.data(), count});
    }
};

PassTimer::PassTimer(Context& owner) : context(owner) {}
PassTimer::~PassTimer() = default;

void PassTimer::create() {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical, &count, families.data());
    const auto bits = context.family < count ? families[context.family].timestampValidBits : 0u;
    const double period = context.properties.limits.timestampPeriod;
    if (!bits || bits > 64 || !std::isfinite(period) || period <= 0) {
        supported = false;
        return;
    }
    auto next = std::make_unique<Queries>();
    next->period = period;
    next->mask = UINT64_MAX >> (64 - bits);
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = Queries::capacity + 1;
    next->pool =
        decltype(next->pool)::make(context.device, "Create Vulkan pass timestamps", vkCreateQueryPool, &info);
    queries = std::move(next);
}

VkCommandBuffer PassTimer::begin() {
    const auto cmd = context.begin();
    recording = VK_NULL_HANDLE; // Also forget an abandoned recording.
    auto* const profiler = render::Profiler::active();
    if (queries && std::exchange(queries->pending, false) && profiler)
        queries->collect(context.device, *profiler);
    if (!profiler || !profiler->ticket() || !supported)
        return cmd;
    if (!queries)
        create();
    if (queries) {
        queries->ticket = profiler->ticket();
        queries->count = 0;
        recording = cmd;
        // Reset outside every render pass. No host reset feature is needed.
        vkCmdResetQueryPool(cmd, queries->pool, 0, Queries::capacity + 1);
    }
    return cmd;
}

void PassTimer::mark(const char* name) {
    auto& q = *queries;
    if (q.count == Queries::capacity) {
        recording = VK_NULL_HANDLE; // Omit an oversized submission in full.
        return;
    }
    // Adjacent passes share a boundary. This measures the increment in
    // completion time and avoids charging overlapping work twice.
    const auto stage = q.count ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    vkCmdWriteTimestamp(recording, stage, q.pool, q.count);
    q.spans[q.count++].name = name;
}

void PassTimer::submit(VkImage display, VkExtent2D extent) {
    const auto cmd = std::exchange(recording, VkCommandBuffer{});
    const bool measured = cmd && queries->count;
    if (measured)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries->pool, queries->count);
    if (display)
        context.present(display, extent);
    if (measured)
        queries->sent = render::detail::profileNow();
    context.submit();
    if (measured)
        queries->pending = true;
}
} // namespace engine::gpu::vk
