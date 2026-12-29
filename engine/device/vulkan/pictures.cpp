// SPDX-License-Identifier: MIT
#include "pictures.hpp"
#include <cstring>

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto destination = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
constexpr auto write = VK_ACCESS_TRANSFER_WRITE_BIT;
constexpr auto copy = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto read = VK_ACCESS_SHADER_READ_BIT;
constexpr auto shading = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;

// Parts can overlap after a second stroke or coalescing. A copy command
// must not have overlapping destinations. Each merged area uses final texels.
void combine(std::vector<PictureRect>& list, PictureRect r) {
    for (size_t i = 0; i < list.size();) {
        const auto a = list[i];
        if (a.x + a.width <= r.x || r.x + r.width <= a.x || a.y + a.height <= r.y || r.y + r.height <= a.y) {
            ++i;
            continue;
        }
        const auto x = std::min(r.x, a.x), y = std::min(r.y, a.y);
        r = {x, y, std::max(r.x + r.width, a.x + a.width) - x, std::max(r.y + r.height, a.y + a.height) - y};
        list[i] = list.back();
        list.pop_back();
        i = 0;
    }
    list.push_back(r);
}

size_t uploadBytes(std::span<const PictureRect> parts, unsigned texelBytes) {
    std::vector<PictureRect> updates;
    for (auto part : parts)
        combine(updates, part);
    size_t bytes = 0;
    for (auto r : updates) {
        bytes = (bytes + 3) & ~size_t(3);
        bytes += size_t(r.width) * r.height * texelBytes;
    }
    return bytes;
}
} // namespace

Pictures::Pictures(Context& ctx, std::span<const HostPicture> shapes) {
    layout = descriptorLayout(ctx.device, {{5, texture, fragment}, {6, texture, fragment}});
    pool = descriptorPool(ctx.device, 1, {{texture, 2}});
    set = allocate(ctx.device, pool, layout);
    entries.reserve(shapes.size());
    for (const auto& shape : shapes) {
        auto& e = entries.emplace_back();
        e.bytes = detail::texelBytes(shape.format);
        e.image = Image(ctx, {shape.width, shape.height}, e.bytes == 1 ? VK_FORMAT_R8_UNORM : output,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        e.pixels.resize(size_t(shape.width) * shape.height * e.bytes);
    }
    for (unsigned i = 0; i < maxHostPictures; ++i)
        bindTexture(ctx.device, set, 5 + i, entries.at(i < entries.size() ? i : 0).image.view);
}

void Pictures::paint(unsigned id, const PictureRect& r, std::span<const uint8_t> data, unsigned stride) {
    auto& e = entries.at(id);
    e.changed.add(r);
    for (unsigned y = 0; y < r.height; ++y)
        std::memcpy(e.pixels.data() + (size_t(r.y + y) * e.image.extent.width + r.x) * e.bytes,
                    data.data() + size_t(y) * stride * e.bytes, size_t(r.width) * e.bytes);
}

uint64_t Pictures::pendingBytes(unsigned flight) const {
    uint64_t need = 0;
    for (const auto& e : entries) {
        if (e.initialized && e.changed.parts().empty())
            continue;
        const auto bytes = uploadBytes(e.changed.parts(), e.bytes);
        if (bytes > e.transfer[flight].size)
            need += bytes - e.transfer[flight].size;
    }
    return need;
}

uint64_t Pictures::extraBytes() const noexcept {
    uint64_t sum = 0;
    for (const auto& e : entries)
        for (unsigned k = 1; k < Context::maxFlights; ++k)
            sum += e.transfer[k].size;
    return sum;
}

void Pictures::releaseExtra() noexcept {
    for (auto& e : entries)
        for (unsigned k = 1; k < Context::maxFlights; ++k)
            e.transfer[k] = {};
}

void Pictures::reserve(Context& ctx, unsigned flight) {
    for (auto& e : entries) {
        if (e.initialized && e.changed.parts().empty())
            continue;
        const auto bytes = uploadBytes(e.changed.parts(), e.bytes);
        if (bytes > e.transfer[flight].size) {
            e.transfer[flight] = {};
            e.transfer[flight] = Buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
    }
}

void Pictures::upload(Context& ctx, VkCommandBuffer cmd, unsigned flight) {
    for (auto& e : entries) {
        if (e.initialized && e.changed.parts().empty())
            continue;
        std::vector<PictureRect> updates;
        for (auto part : e.changed.parts())
            combine(updates, part);
        std::vector<VkBufferImageCopy> regions;
        size_t bytes = 0;
        for (auto r : updates) {
            bytes = (bytes + 3) & ~size_t(3);
            regions.push_back({bytes,
                               0,
                               0,
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                               {int(r.x), int(r.y), 0},
                               {r.width, r.height, 1}});
            bytes += size_t(r.width) * r.height * e.bytes;
        }
        auto& transfer = e.transfer[flight];
        if (bytes > transfer.size) {
            transfer = {};
            transfer = Buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        for (size_t i = 0; i < updates.size(); ++i) {
            const auto r = updates[i];
            const size_t row = size_t(r.width) * e.bytes;
            for (unsigned y = 0; y < r.height; ++y)
                transfer.write(e.pixels.data() + (size_t(r.y + y) * e.image.extent.width + r.x) * e.bytes,
                               row, regions[i].bufferOffset + y * row);
        }
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.image = e.image.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        auto move = [&](VkImageLayout old, VkImageLayout next, VkAccessFlags before, VkAccessFlags after,
                        VkPipelineStageFlags src, VkPipelineStageFlags dst) {
            barrier.oldLayout = old;
            barrier.newLayout = next;
            barrier.srcAccessMask = before;
            barrier.dstAccessMask = after;
            vkCmdPipelineBarrier(cmd, src, dst, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        };
        if (!e.initialized) {
            move(VK_IMAGE_LAYOUT_UNDEFINED, destination, 0, write, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, copy);
            constexpr VkClearColorValue zero{};
            vkCmdClearColorImage(cmd, e.image.image, destination, &zero, 1, &barrier.subresourceRange);
            if (!regions.empty())
                move(destination, destination, write, write, copy, copy);
        } else {
            move(sampled, destination, read, write, shading, copy);
        }
        if (!regions.empty())
            vkCmdCopyBufferToImage(cmd, transfer.buffer, e.image.image, destination,
                                   uint32_t(regions.size()), regions.data());
        move(destination, sampled, write, read, copy, shading);
    }
}

void Pictures::submitted() {
    for (auto& e : entries) {
        e.initialized = true;
        e.changed.clear();
    }
}
} // namespace engine::gpu::vk
