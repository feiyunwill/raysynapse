// SPDX-License-Identifier: MIT
#include "terrain.hpp"
#include "pictures.hpp"
#include "layer-upload.hpp"

#include <algorithm>
#include <stdexcept>

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto path = "Vulkan setTerrainLayers";
using layers::destination;
using layers::sampled;
using layers::transition;
} // namespace

TerrainLayers::TerrainLayers(Context& ctx, const Pictures* host)
    : context(ctx), pictures(host ? host->set : VK_NULL_HANDLE), compression(support(ctx)) {
    std::vector<Slot> bindings{{0, texture, fragment},
                               {1, texture, fragment},
                               {2, texture, fragment},
                               {3, texture, fragment},
                               {4, storage, fragment}};
    if (pictures)
        for (unsigned i = 0; i < maxHostPictures; ++i)
            bindings.push_back({5 + i, texture, fragment});
    layout = descriptorLayout(ctx.device, bindings);
    for (int kind = 0; kind < 3; ++kind) {
        const auto texel = detail::terrainDefault(kind);
        defaults.arrays[size_t(kind)] = layers::upload(ctx, compression, std::array{&texel}, 4, path);
    }
    constexpr uint8_t first[]{255, 0, 0, 0};
    defaults.weights = uploadedImage(ctx, {1, 1}, 1, output, std::as_bytes(std::span(first)));
    bind(defaults, detail::terrainDefaultPlacement());
}

void TerrainLayers::bind(Layers& layers, const detail::TerrainPlacementData& data) {
    const auto d = context.device;
    layers.placement = Buffer(context, sizeof(data), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    layers.placement.write(&data, sizeof(data));
    layers.pool = descriptorPool(d, 1, {{texture, 4u + (pictures ? maxHostPictures : 0u)}, {storage, 1}});
    const auto group = layers.group = allocate(d, layers.pool, layout);
    for (unsigned kind = 0; kind < 3; ++kind) {
        const auto view = layers.arrays[kind].view;
        bindTexture(d, group, kind, view ? view : defaults.arrays[kind].view);
    }
    bindTexture(d, group, 3, layers.weights.view);
    bindBuffer(d, group, 4, storage, layers.placement);
    if (pictures) {
        const VkCopyDescriptorSet copy{
            VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, nullptr, pictures, 5, 0, group, 5, 0, maxHostPictures};
        vkUpdateDescriptorSets(d, 0, nullptr, 1, &copy);
    }
}

VkDescriptorSet TerrainLayers::set(unsigned material) const {
    for (const auto& entry : slots)
        if (entry.material == material && entry.group)
            return entry.group;
    return defaults.group;
}

uint64_t TerrainLayers::place(unsigned material, unsigned slot, const detail::TerrainPack& pack) {
    auto& previous = slots.at(slot);
    const auto limit = context.properties.limits.maxImageDimension2D;
    if (pack.columns > limit || pack.rows > limit)
        throw std::invalid_argument("Terrain weight map exceeds the Vulkan texture size limit");
    uint64_t bytes = sizeof(pack.placement) + pack.weights.size();
    for (const auto& maps : pack.maps)
        for (const auto* map : maps) {
            const auto [format, size] = detail::plannedTextureFormat(*map, compression, path);
            bytes += size;
            if (map->width > limit || map->height > limit || !filterable(context, imageFormat(format)))
                throw std::invalid_argument("Cannot sample Vulkan terrain layer map: " + map->name);
        }

    Layers next;
    next.material = material;
    for (size_t kind = 0; kind < pack.maps.size(); ++kind)
        if (!pack.maps[kind].empty())
            next.arrays[kind] = layers::upload(context, compression, pack.maps[kind], 4, path);
    next.weights =
        uploadedImage(context, {pack.columns, pack.rows}, 1, output, std::as_bytes(std::span(pack.weights)));
    bind(next, pack.placement);
    // The setup uploads waited for the old slot's last use. A failed
    // replacement leaves that slot, including any queued strokes, intact.
    previous = std::move(next);
    return bytes;
}

uint64_t TerrainLayers::paint(unsigned slot, uint32_t column, uint32_t row, uint32_t columns, uint32_t rows,
                              std::span<const uint8_t> rgba) {
    auto& entry = slots.at(slot);
    const auto size = entry.weights.extent;
    if (!columns || !rows || column >= size.width || row >= size.height || columns > size.width - column ||
        rows > size.height - row || rgba.size() != uint64_t(columns) * rows * 4)
        throw std::invalid_argument("Vulkan terrain paint is outside the uploaded weight map");
    const VkBufferImageCopy copy{0,
                                 0,
                                 0,
                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                 {int32_t(column), int32_t(row), 0},
                                 {columns, rows, 1}};
    entry.pending.push_back({copy, {rgba.begin(), rgba.end()}});
    return rgba.size();
}

bool TerrainLayers::pending() const noexcept {
    for (const auto& entry : slots)
        if (!entry.pending.empty())
            return true;
    return false;
}

void TerrainLayers::upload(VkCommandBuffer cmd) {
    for (auto& entry : slots) {
        if (entry.pending.empty()) {
            if (context.finished())
                entry.transfer = {};
            continue;
        }
        size_t bytes = 0;
        for (auto& stroke : entry.pending) {
            if (stroke.data.size() > SIZE_MAX - bytes)
                throw std::length_error("Vulkan terrain paints exceed staging limits");
            stroke.copy.bufferOffset = bytes;
            bytes += stroke.data.size();
        }
        if (entry.transfer.size < bytes)
            entry.transfer = Buffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        for (const auto& stroke : entry.pending)
            entry.transfer.write(stroke.data.data(), stroke.data.size(), size_t(stroke.copy.bufferOffset));
        // Overlapping strokes are ordered. A copy with overlapping destination
        // regions cannot represent the public last-write-wins contract.
        auto before = sampled;
        for (const auto& stroke : entry.pending) {
            transition(cmd, entry.weights.image, before, destination);
            vkCmdCopyBufferToImage(cmd, entry.transfer.buffer, entry.weights.image, destination, 1,
                                   &stroke.copy);
            before = destination;
        }
        transition(cmd, entry.weights.image, destination, sampled);
    }
}

void TerrainLayers::submitted() {
    for (auto& entry : slots)
        entry.pending.clear();
}
} // namespace engine::gpu::vk
