// SPDX-License-Identifier: MIT
#include "geometry.hpp"
#include "../transcode.hpp"

namespace engine::gpu::vk {
Geometry::Geometry(Context& context, render::Scene& scene, const Config& config)
    : skin(scene), draws(scene.draws) {
    if (draws.size() > context.properties.limits.maxStorageBufferRange / sizeof(render::Instance) ||
        scene.materials.size() > UINT32_MAX / 3 || scene.indices.size() > UINT32_MAX ||
        scene.vertices.size() > UINT32_MAX)
        throw std::length_error("Scene exceeds Vulkan geometry or descriptor limits");
    runs = scene.instanceRuns;
    for (const auto& draw : draws) {
        if (draw.material >= scene.materials.size() || draw.node >= scene.nodes.size() ||
            draw.firstIndex > scene.indices.size() ||
            draw.indexCount > scene.indices.size() - draw.firstIndex)
            throw std::invalid_argument("Vulkan draw references a missing material, node or index range");
    }
    for (const auto index : scene.indices)
        if (index >= scene.vertices.size())
            throw std::invalid_argument("Vulkan index references a missing vertex");
    for (const auto& material : scene.materials)
        twoSided.push_back(material.doubleSided);
    maps = render::bindMaterials(scene);
    textures = TextureSet(context, scene, config);
    // Empty scenes still need valid descriptor ranges and index/vertex bindings.
    auto upload = [&](auto& records, VkBufferUsageFlags usage) {
        const auto bytes = std::as_bytes(std::span(records));
        Buffer buffer(context, std::max<size_t>(4, bytes.size()), usage);
        if (!bytes.empty())
            buffer.write(bytes.data(), bytes.size());
        return buffer;
    };
    vertices = upload(scene.vertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    indices = upload(scene.indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    instances = Buffer(context, std::max<size_t>(1, draws.size()) * sizeof(render::Instance),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    materials = descriptorLayout(context.device,
                                 {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT},
                                  {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT},
                                  {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT}});
    original = bind(context, nullptr, config);
}

Geometry::Bindings Geometry::bind(Context& context, const detail::MapSet* plan, const Config& config,
                                  std::span<const VkImageView> monitors) const {
    Bindings next;
    if (maps.empty())
        return next;
    const auto d = context.device;
    if (plan && !plan->images.empty()) {
        (void)detail::measureResolvedMapSet(*plan, textures.stats.support, "Vulkan setMaterialMaps");
        next.overlays = TextureSet(context, plan->images, config);
    }
    const auto count = uint32_t(maps.size());
    next.pool = descriptorPool(d, count, {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3 * count}});
    next.sets.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto set = allocate(d, next.pool, materials);
        for (unsigned j = 0; j < 3; ++j) {
            VkImageView view = textures.images.at(maps[i][j]).view;
            if (plan && plan->table[i * 3 + j] != UINT32_MAX)
                view = next.overlays.images.at(plan->table[i * 3 + j]).view;
            if (!j && !monitors.empty() && monitors[i])
                view = monitors[i];
            bindTexture(d, set, j, view);
        }
        next.sets.push_back(set);
    }
    return next;
}

void Geometry::upload(std::span<const render::Instance> values) {
    if (values.size() != draws.size())
        throw std::invalid_argument("Unexpected Vulkan instance count");
    for (const auto& range : skin.ranges())
        vertices.write(range.bytes.data(), range.bytes.size(), range.offset);
    if (!values.empty())
        instances.write(values.data(), values.size_bytes());
}

void Geometry::use(VkCommandBuffer cmd) const {
    if (deformation)
        deformation->encode(cmd, vertices);
    constexpr VkDeviceSize first = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buffer, &first);
    vkCmdBindIndexBuffer(cmd, indices.buffer, 0, VK_INDEX_TYPE_UINT32);
}
} // namespace engine::gpu::vk
