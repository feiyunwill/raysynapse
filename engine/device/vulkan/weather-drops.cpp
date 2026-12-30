// SPDX-License-Identifier: MIT
#include "weather-drops.hpp"
#include "pages.hpp"
#include "../passes/weather.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto writable = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto vertex = VK_SHADER_STAGE_VERTEX_BIT;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkExtent2D cells{detail::veilAcross, detail::veilDown};

void shells(VkCommandBuffer cmd, VkImage image, bool writing) {
    VkImageMemoryBarrier change{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    change.image = image;
    change.srcQueueFamilyIndex = change.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    change.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, detail::veilShells};
    change.oldLayout = writing ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    change.newLayout = writing ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    change.srcAccessMask = writing ? 0 : VK_ACCESS_SHADER_WRITE_BIT;
    change.dstAccessMask = writing ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, writing ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : stage,
                         writing ? stage : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &change);
}
void publish(VkCommandBuffer cmd, VkPipelineStageFlags next) {
    VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, stage, next, 0, 1, &ready, 0, nullptr, 0, nullptr);
}
} // namespace

WeatherDrops::WeatherDrops(Context& ctx, const Config& config, const Buffer& frame, const Image& normals,
                           const Pages* pages) {
    const auto device = ctx.device;
    if (ctx.properties.limits.maxPerStageDescriptorStorageBuffers < (pages ? 5u : 4u))
        throw std::invalid_argument("Vulkan weather with page shadows needs five compute storage buffers");
    pool = descriptorPool(device, 4, {{uniform, 6}, {texture, 7}, {storage, 11}, {filter, 5}, {writable, 1}});
    const auto load = [&](const std::string& name) {
        return shader(device, config.shaderDirectory / ("weather-" + name + ".spv"));
    };
    const auto kernel = [&](Kernel& k, const char* name, std::span<const Slot> slots) {
        k.bindings = descriptorLayout(device, slots);
        k.layout = pipelineLayout(device, {k.bindings});
        k.pipeline = computePipeline(ctx, k.layout, load(name));
        k.set = allocate(device, pool, k.bindings);
    };
    const Slot shade[]{{20, uniform, compute}, {21, storage, compute}, {23, texture, compute}};
    kernel(behind, "behind", shade);
    std::vector<Slot> slots{{0, uniform, compute},  {3, texture, compute},  {5, storage, compute},
                            {12, storage, compute}, {20, uniform, compute}, {22, storage, compute}};
    slots.reserve(11);
    if (pages)
        slots.insert(
            slots.end(),
            {{7, storage, compute}, {8, texture, compute}, {9, filter, compute}, {10, filter, compute}});
    slots.push_back({21, storage, compute});
    kernel(drops, pages ? "drops-pages" : "drops", slots);
    slots.back() = {24, writable, compute};
    kernel(distant, pages ? "veil-pages" : "veil", slots);
    for (auto group : {drops.set, distant.set}) {
        bindBuffer(device, group, 0, uniform, frame);
        bindTexture(device, group, 3, normals.view);
        if (pages)
            pages->bind(group);
    }

    overlay = overlayPass(device, hdr);
    bindings = descriptorLayout(device, {{20, uniform, vertex | fragment},
                                         {21, storage, vertex},
                                         {23, texture, fragment},
                                         {24, texture, fragment},
                                         {25, filter, fragment}});
    set = allocate(device, pool, bindings);
    layout = pipelineLayout(device, {bindings});
    linear = sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    bindSampler(device, set, 25, linear);
    const auto draw = [&](const std::string& name) {
        return graphics(ctx, {.pass = overlay,
                                 .layout = layout,
                                 .vs = load(name + "-vs"),
                                 .ps = load(name + "-ps"),
                                 .mesh = false,
                                 .twoSided = true,
                                 .depth = false,
                                 .blended = true,
                                 .premultiplied = true,
                                 .preserveAlpha = true});
    };
    paint = draw("drops");
    veil = draw("veil");
}

void WeatherDrops::replacePages(const Pages& pages) {
    pages.bind(drops.set);
    pages.bind(distant.set);
}

void WeatherDrops::prepare(Context& ctx, const detail::DropPlan& plan, const Buffer& lights,
                           const Buffer& air, const Image& history) {
    count = 0;
    count = passes::weather::checkedDrops(plan.count, plan.drops);
    if (!count)
        return;
    const auto d = ctx.device;
    if (!shine.image) {
        constexpr auto use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        constants = Buffer(ctx, sizeof(detail::DropFrame),
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        falling = Buffer(ctx, detail::dropBytes * detail::dropCapacity, use, Buffer::Placement::local);
        background =
            Buffer(ctx, 16ull * detail::behindAcross * detail::behindDown, use, Buffer::Placement::local);
        // The shared drop vertex shader expects the four corners of a
        // triangle strip. Six indices keep those IDs with a triangle list.
        constexpr uint16_t ids[]{0, 1, 2, 2, 1, 3};
        corners = Buffer(ctx, sizeof(ids), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        corners.write(ids, sizeof(ids));
        shine = Image(ctx, cells, hdr, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT, 1, detail::veilShells);
        for (auto group : {behind.set, drops.set, distant.set, set})
            bindBuffer(d, group, 20, uniform, constants);
        bindBuffer(d, behind.set, 21, storage, background);
        for (auto group : {drops.set, distant.set})
            bindBuffer(d, group, 22, storage, background);
        for (auto group : {drops.set, set})
            bindBuffer(d, group, 21, storage, falling);
        bindStorageImage(d, distant.set, 24, shine.view);
        bindTexture(d, set, 24, shine.view);
    }
    constants.write(&plan.frame, sizeof(plan.frame));
    extent = history.extent;
    for (auto group : {behind.set, set})
        bindTexture(d, group, 23, history.view);
    for (auto group : {drops.set, distant.set}) {
        bindBuffer(d, group, 5, storage, lights);
        bindBuffer(d, group, 12, storage, air);
    }
}

void WeatherDrops::encode(VkCommandBuffer cmd, VkFramebuffer frame, const Buffer* shares) const {
    if (!count)
        return;
    if (shares)
        AirVolume::ambient(cmd, *shares, constants, {0, offsetof(detail::DropFrame, around), 64},
                           stage | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    // Sample resolved colour and distance. Draw over the linear picture,
    // leaving the opaque temporal history free of streaks and splashes.
    const auto sampleBehind = [&](glm::uvec3 n) {
        dispatch(cmd, behind.layout, behind.pipeline, behind.set, n.x, n.y, n.z);
        publish(cmd, stage);
    };
    const auto nearDrops = [&](glm::uvec3 n) {
        dispatch(cmd, drops.layout, drops.pipeline, drops.set, n.x, n.y, n.z);
    };
    const auto light = [&](glm::uvec3 n) {
        shells(cmd, shine.image, true);
        dispatch(cmd, distant.layout, distant.pipeline, distant.set, n.x, n.y, n.z);
        shells(cmd, shine.image, false);
    };
    passes::weather::move(count, sampleBehind, nearDrops, light);
    publish(cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
    beginPass(cmd, overlay, frame, extent, {}, false, -1);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    passes::weather::overlay(count, [&] {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, veil);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }, [&](unsigned instances) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, paint);
        vkCmdBindIndexBuffer(cmd, corners.buffer, 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(cmd, 6, instances, 0, 0, 0);
    });
    vkCmdEndRenderPass(cmd);
}

uint64_t WeatherDrops::memory() const noexcept {
    return constants.size + falling.size + background.size + corners.size +
           (shine.image ? 8ull * cells.width * cells.height * detail::veilShells : 0);
}
} // namespace engine::gpu::vk
