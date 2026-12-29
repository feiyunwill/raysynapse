// SPDX-License-Identifier: MIT
#pragma once

#include "resources.hpp"
#include "../transcode.hpp"
#include <algorithm>
#include <stdexcept>

namespace engine::gpu::vk::layers {
inline constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
inline constexpr auto destination = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

inline void transition(VkCommandBuffer cmd, VkImage image, VkImageLayout before, VkImageLayout after,
                       uint32_t mips = 1, uint32_t layers = 1) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, layers};
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = before;
    barrier.newLayout = after;
    constexpr auto copy = VK_PIPELINE_STAGE_TRANSFER_BIT;
    constexpr auto read = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    auto from = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (before == sampled) {
        from = read;
        barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    } else if (before == destination) {
        from = copy;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    barrier.dstAccessMask = after == sampled ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, from, after == sampled ? read : copy, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// The caller validates matching formats and mip layouts.
// Stage one array at a time. Unused slices repeat the last supplied layer
// directly from staging so they need no extra CPU copy or upload credit.
inline Image upload(Context& ctx, render::CompressionSupport compression,
                    std::span<const render::Texture* const> maps, uint32_t slices, std::string_view path) {
    if (maps.empty() || maps.size() > slices)
        throw std::invalid_argument("Invalid Vulkan texture array size");
    const auto& first = *maps.front();
    const auto [format, stride] = detail::plannedTextureFormat(first, compression, path);
    if (!filterable(ctx, imageFormat(format)))
        throw std::invalid_argument("Cannot filter Vulkan texture array: " + first.name);
    if (!stride || stride > SIZE_MAX / maps.size())
        throw std::length_error("Texture array exceeds Vulkan staging limits");
    Image array(ctx, {first.width, first.height}, imageFormat(format),
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                first.levels, slices);
    Buffer staging(ctx, stride * maps.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    for (size_t i = 0; i < maps.size(); ++i) {
        const auto resolved = detail::resolveTexture(*maps[i], compression, path);
        const auto& src = resolved.texture();
        if (src.format != format || src.bytes.size() != stride || src.width != first.width ||
            src.height != first.height || src.levels != first.levels)
            throw std::invalid_argument("Vulkan texture layer changed during upload: " + src.name);
        staging.write(src.bytes.data(), src.bytes.size(), size_t(stride) * i);
    }

    std::vector<VkBufferImageCopy> regions;
    for (uint32_t layer = 0; layer < slices; ++layer) {
        const auto start = stride * std::min<size_t>(layer, maps.size() - 1);
        uint64_t offset = start;
        for (uint32_t mip = 0; mip < first.levels; ++mip) {
            const auto w = std::max(1u, first.width >> mip);
            const auto h = std::max(1u, first.height >> mip);
            regions.push_back({offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1}, {}, {w, h, 1}});
            offset += render::mipByteSize(format, w, h);
        }
        if (offset - start != stride)
            throw std::invalid_argument("Invalid Vulkan texture array mip layout: " + first.name);
    }
    auto cmd = ctx.begin();
    transition(cmd, array.image, VK_IMAGE_LAYOUT_UNDEFINED, destination, first.levels, slices);
    vkCmdCopyBufferToImage(cmd, staging.buffer, array.image, destination, uint32_t(regions.size()),
                           regions.data());
    transition(cmd, array.image, destination, sampled, first.levels, slices);
    ctx.submit();
    ctx.wait();
    return array;
}
} // namespace engine::gpu::vk::layers
