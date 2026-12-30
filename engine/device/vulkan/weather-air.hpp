// SPDX-License-Identifier: MIT
#pragma once

#include "resources.hpp"
#include "../open-sky-bolt.hpp"
#include "../passes/weather.hpp"

namespace engine::gpu::vk {
// The sky's GPU light estimates and optional cloud shadow already refer
// to this view. The camera submits it before another view recycles them.
struct SkyMedia {
    const Buffer* shares{};
    const Buffer* shadow{};
    glm::vec2 carried{0};
    glm::vec3 lightning{0};
    detail::FlashHead strike{};
};

class AirVolume {
  public:
    static constexpr VkDeviceSize everywhere = 64, fog = 80;
    Buffer buffer;
    detail::AirTable table{};
    SkyMedia sky{};

    // True if old shelter and tile uploads must be copied again.
    bool prepare(Context& ctx, const detail::AirTable& next, const SkyMedia& light) {
        if (next.bytes > ctx.properties.limits.maxStorageBufferRange)
            throw std::invalid_argument("Vulkan sky, weather and fog exceed maxStorageBufferRange. Increase "
                                        "fogTile or reduce fogSlices.");
        const bool replace = buffer.size < next.bytes;
        if (replace) {
            ctx.wait();
            buffer =
                Buffer(ctx, next.bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       Buffer::Placement::local);
        }
        table = next;
        sky = light;
        return replace;
    }

    void begin(VkCommandBuffer cmd) const {
        const auto copy = sky.shadow ? passes::weather::cloudCopy(table, sky.shadow->size, buffer.size)
                                     : passes::weather::Transfer{};
        VkMemoryBarrier prior{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        prior.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        prior.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &prior, 0, nullptr, 0, nullptr);
        const auto header = detail::airHeader(table);
        vkCmdUpdateBuffer(cmd, buffer.buffer, 0, sizeof(header), header.data());
        if (sky.shadow) {
            const VkBufferCopy region{copy.source, copy.target, copy.bytes};
            vkCmdCopyBuffer(cmd, sky.shadow->buffer, buffer.buffer, 1, &region);
        }
    }
    // Apply the GPU estimate after CPU constants have been uploaded, before
    // either fog injection or the drop shaders read their uniform buffer.
    static void ambient(VkCommandBuffer cmd, const Buffer& shares, const Buffer& destination,
                        const VkBufferCopy& region, VkPipelineStageFlags stages) {
        vkCmdCopyBuffer(cmd, shares.buffer, destination.buffer, 1, &region);
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, stages, 0, 1, &ready, 0, nullptr, 0,
                             nullptr);
    }
};
} // namespace engine::gpu::vk
