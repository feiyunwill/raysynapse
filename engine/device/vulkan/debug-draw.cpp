// SPDX-License-Identifier: MIT
#include "debug-draw.hpp"
#include <bit>
#include <stdexcept>

namespace engine::gpu::vk {
DebugPass::DebugPass(Context& context, const std::filesystem::path& directory, VkRenderPass overlay) {
    const auto d = context.device;
    bindings = descriptorLayout(d, {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT},
                                    {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT}});
    layout = pipelineLayout(d, {bindings});
    program = build(context, directory, overlay);
    frame = Buffer(context, sizeof(detail::DebugFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    pool = descriptorPool(d, 1,
                          {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                           {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1}});
    set = allocate(d, pool, bindings);
    bindBuffer(d, set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frame);
}

Program DebugPass::build(const Context& context, const std::filesystem::path& directory,
                         VkRenderPass target) const {
    const auto d = context.device;
    return graphics(context, {.pass = target,
                        .layout = layout,
                        .vs = shader(d, directory / "debug-draw-vs.spv"),
                        .ps = shader(d, directory / "debug-draw-ps.spv"),
                        .mesh = false,
                        .twoSided = true,
                        .depth = false,
                        .blended = true});
}

void DebugPass::enableHdr(const Context& context, const std::filesystem::path& directory, VkRenderPass target) {
    if (!extended)
        extended = build(context, directory, target);
}

void DebugPass::prepare(Context& context, const detail::DebugWork& work, VkImageView history, float white) {
    const auto bytes = std::span(work.records).size_bytes();
    if (bytes > context.properties.limits.maxStorageBufferRange)
        throw std::length_error("Too many Vulkan debug shapes for a storage buffer");
    if (records.size < bytes)
        records = Buffer(context, std::bit_ceil(bytes), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    records.write(work.records.data(), bytes);
    auto values = work.frame;
    high = white > 0;
    values.size.z = white;
    frame.write(&values, sizeof(values));
    bindBuffer(context.device, set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, records, 0, bytes);
    bindTexture(context.device, set, 2, history);
    count = static_cast<uint32_t>(work.records.size());
}

void DebugPass::draw(VkCommandBuffer cmd) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, high ? extended : program);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    vkCmdDraw(cmd, 6, count, 0, 0);
}
} // namespace engine::gpu::vk
