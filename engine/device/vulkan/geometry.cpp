// SPDX-License-Identifier: MIT
#include "geometry.hpp"
#include "lobes.hpp"
#include "../transcode.hpp"
#include <algorithm>
#include <bit>

namespace engine::gpu::vk {
namespace {
constexpr auto editableUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr auto vertexUsage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | editableUsage;
constexpr auto indexUsage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | editableUsage;

struct BounceSky {
    uint32_t bounce;
    float sky;
};
using Lamps = decltype(render::BakedLight::lamps);
static_assert(sizeof(BounceSky) == 8 && sizeof(Lamps) == 4);
constexpr auto white = render::BakedLight{}.lamps;

bool allOpen(const render::Scene& scene, size_t first, size_t count) {
    bool open = true;
    render::detail::writeBaked(scene, first, count, [&](size_t, std::span<const render::BakedLight> rows) {
        open = open && std::ranges::all_of(rows, [](const auto& row) { return row.lamps == white; });
    });
    return open;
}

// Pack in bounded blocks, including when a single dense span covers the whole scene.
template <class T>
void splitRows(Buffer& buffer, size_t offset, const render::Scene& scene, size_t first, size_t count) {
    std::array<T, 1024> scratch;
    render::detail::writeBaked(scene, first, count, [&](size_t at, std::span<const render::BakedLight> rows) {
        while (!rows.empty()) {
            const size_t n = std::min(rows.size(), scratch.size());
            for (size_t i = 0; i < n; ++i) {
                if constexpr (std::is_same_v<T, Lamps>)
                    scratch[i] = rows[i].lamps;
                else
                    scratch[i] = {rows[i].bounce, rows[i].sky};
            }
            buffer.write(scratch.data(), n * sizeof(T), offset + (at - first) * sizeof(T));
            rows = rows.subspan(n);
            at += n;
        }
    });
}

// Decode only the requested rows. The callback uses absolute vertex IDs,
// while each edit occupies a separate range in the staging buffer.
void writeBakedRows(Buffer& buffer, size_t offset, const render::Scene& scene, size_t first, size_t count) {
    render::detail::writeBaked(scene, first, count, [&](size_t at, std::span<const render::BakedLight> rows) {
        buffer.write(rows.data(), rows.size_bytes(), offset + (at - first) * sizeof(render::BakedLight));
    });
}
} // namespace
Geometry::Geometry(Context& context, render::Scene& scene, const Geometry* previous)
    : owner(context), skin(previous ? previous->skin : detail::SkinUpload(scene)), draws(scene.draws),
      source(scene) {
    vertexBytes = scene.vertices.size() * sizeof(render::Vertex);
    indexBytes = scene.indices.size() * sizeof(uint32_t);
    if (previous) {
        if (vertexBytes < previous->vertexBytes || indexBytes < previous->indexBytes ||
            draws.size() < previous->draws.size() || scene.materials.size() < previous->maps.size())
            throw std::invalid_argument("A scene can only grow under its device");
        skin.rebind();
        pictures = previous->pictures;
        terrain = previous->terrain;
    }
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
    maps = previous ? render::boundMaterials(scene) : render::bindMaterials(scene);
    materials = descriptorLayout(context.device,
                                 {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT},
                                  {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT},
                                  {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_SHADER_STAGE_FRAGMENT_BIT}});
}

Geometry::Geometry(Context& context, render::Scene& scene, const Config& config, const Quality* quality)
    : Geometry(context, scene, nullptr) {
    textures = TextureSet(context, scene, config);
    // Empty scenes still need valid descriptor ranges and index/vertex bindings.
    auto upload = [&](auto& records, VkBufferUsageFlags usage) {
        const auto bytes = std::as_bytes(std::span(records));
        Buffer buffer(context, std::max<size_t>(4, bytes.size()), usage);
        if (!bytes.empty())
            buffer.write(bytes.data(), bytes.size());
        return buffer;
    };
    const auto& limits = context.properties.limits;
    const bool direct = quality && detail::fitsSkinOutput(quality->skinning,
                                                          limits.minStorageBufferOffsetAlignment,
                                                          limits.maxStorageBufferRange);
    VkBufferUsageFlags usage = vertexUsage | RayDevice::input(context.rayQueries);
    if (direct)
        usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    vertices = upload(scene.vertices, usage);
    indices = upload(scene.indices, indexUsage | RayDevice::input(context.rayQueries));
    if (quality && (quality->skinning || quality->computeBend))
        deformation = std::make_unique<Deform>(context, config, *quality, scene, skin,
                                               direct ? &vertices : nullptr);
    if (quality && quality->bakedLight) {
        // Match the native split threshold. The pipeline layout stays fixed
        // when an edit later changes the lamp stride from zero to four.
        const auto count = scene.vertices.size();
        context.splitLamps = context.dynamicStride() && count >= 65536 && allOpen(scene, 0, count);
        bakedBytes = count * (context.splitLamps ? sizeof(BounceSky) : sizeof(render::BakedLight));
        baked = Buffer(context, std::max<size_t>(4, bakedBytes), vertexUsage);
        if (context.splitLamps) {
            splitRows<BounceSky>(baked, 0, scene, 0, count);
            lampBytes = sizeof(Lamps);
            lamps = Buffer(context, lampBytes, vertexUsage);
            lamps.write(white.data(), sizeof(white));
        } else
            writeBakedRows(baked, 0, scene, 0, count);
    }
    instances = Buffer(context, std::max<size_t>(1, draws.size()) * sizeof(render::Instance),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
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
            VkImageView view = textures.images.at(maps[i][j]).view();
            if (plan && plan->table[i * 3 + j] != UINT32_MAX)
                view = next.overlays.images.at(plan->table[i * 3 + j]).view();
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
    owner.bindVertex(cmd, 0, vertices.buffer, 0, sizeof(render::Vertex));
    vkCmdBindIndexBuffer(cmd, indices.buffer, 0, VK_INDEX_TYPE_UINT32);
}

void Geometry::bindLight(VkCommandBuffer cmd) const {
    if (!baked.buffer)
        return;
    owner.bindVertex(cmd, 2, baked.buffer, 0, lamps.buffer ? sizeof(BounceSky) : sizeof(render::BakedLight));
    if (lamps.buffer)
        owner.bindVertex(cmd, 3, lamps.buffer, 0, lampBytes == sizeof(Lamps) ? 0 : sizeof(Lamps));
}

namespace {
// Union overlapping writes before recording. Vulkan copy regions may not
// overlap, and each byte should count once toward the upload budget.
std::vector<VkBufferCopy> ranges(std::span<const render::SceneEdit::Range> changes, size_t elements,
                                 size_t stride, size_t& offset) {
    std::vector<VkBufferCopy> result;
    result.reserve(changes.size());
    for (const auto& r : changes) {
        if (r.first > elements || r.count > elements - r.first)
            throw std::invalid_argument("Edited vertices or indices are outside the scene");
        if (r.count)
            result.push_back({0, r.first * stride, r.count * stride});
    }
    std::ranges::sort(result, {}, &VkBufferCopy::dstOffset);
    size_t used = 0;
    for (const auto& copy : result) {
        if (used && result[used - 1].dstOffset + result[used - 1].size >= copy.dstOffset) {
            auto& prev = result[used - 1];
            prev.size = std::max(prev.size, copy.dstOffset + copy.size - prev.dstOffset);
        } else
            result[used++] = copy;
    }
    result.resize(used);
    for (auto& copy : result) {
        if (copy.size > SIZE_MAX - offset)
            throw std::length_error("Scene edit upload is too large");
        copy.srcOffset = offset;
        offset += size_t(copy.size);
    }
    return result;
}
} // namespace

SceneUpdate::SceneUpdate(Context& ctx, Geometry& current, render::Scene& scene, const render::SceneEdit& edit,
                         const Quality& quality, const Config& config)
    : context(ctx), old(current), next(std::make_unique<Geometry>(ctx, scene, &current)) {
    size_t bytes = 0;
    vertexCopies = ranges(edit.vertices, scene.vertices.size(), sizeof(render::Vertex), bytes);
    indexCopies = ranges(edit.indices, scene.indices.size(), sizeof(uint32_t), bytes);
    if (quality.bakedLight) {
        const auto stride = old.lampBytes ? sizeof(BounceSky) : sizeof(render::BakedLight);
        next->bakedBytes = scene.vertices.size() * stride;
        bakedCopies = ranges(edit.vertices, scene.vertices.size(), stride, bytes);
        if (old.lampBytes) {
            const bool varying =
                old.lampBytes > sizeof(Lamps) || std::ranges::any_of(edit.vertices, [&](auto r) {
                    return r.count && !allOpen(scene, r.first, r.count);
                });
            next->lampBytes = (varying ? scene.vertices.size() : 1) * sizeof(Lamps);
            if (varying)
                lampCopies = ranges(edit.vertices, scene.vertices.size(), sizeof(Lamps), bytes);
        }
    }
    storage.uploaded = bytes;
    next->textures = old.textures.edit(ctx, scene, config, edit.textures, storage.uploaded);
    if (quality.lobes)
        next->lobes = std::make_shared<LobeMaps>(ctx, scene, next->textures, config, old.lobes.get());
    next->original = next->bind(ctx, nullptr, config);
    if (bytes) {
        uploads = Buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        const auto pack = [&](const auto& data, const auto& copies) {
            const auto source = std::as_bytes(std::span(data));
            for (const auto& copy : copies)
                uploads.write(source.data() + copy.dstOffset, size_t(copy.size), size_t(copy.srcOffset));
        };
        pack(scene.vertices, vertexCopies);
        pack(scene.indices, indexCopies);
        // Missing bake entries are neutral light. A shortened stream must
        // overwrite any old values for every vertex in the dirty range.
        for (const auto& copy : bakedCopies)
            if (old.lampBytes)
                splitRows<BounceSky>(uploads, size_t(copy.srcOffset), scene,
                                     size_t(copy.dstOffset) / sizeof(BounceSky),
                                     size_t(copy.size) / sizeof(BounceSky));
            else
                writeBakedRows(uploads, size_t(copy.srcOffset), scene,
                               size_t(copy.dstOffset) / sizeof(render::BakedLight),
                               size_t(copy.size) / sizeof(render::BakedLight));
        for (const auto& copy : lampCopies)
            splitRows<Lamps>(uploads, size_t(copy.srcOffset), scene, size_t(copy.dstOffset) / sizeof(Lamps),
                             size_t(copy.size) / sizeof(Lamps));
    }
    const auto grow = [&](Buffer& buffer, const Buffer& prior, size_t required, VkBufferUsageFlags usage) {
        if (required <= prior.size)
            return;
        // A little spare room avoids reallocating for each appended mesh.
        const auto wanted = std::bit_ceil(required);
        const auto capacity = wanted > required + required / 2 ? required : wanted;
        buffer = Buffer(ctx, capacity, usage);
        storage.grew = true;
    };
    grow(next->vertices, old.vertices, next->vertexBytes, vertexUsage | RayDevice::input(ctx.rayQueries));
    grow(next->indices, old.indices, next->indexBytes, indexUsage | RayDevice::input(ctx.rayQueries));
    grow(next->baked, old.baked, next->bakedBytes, vertexUsage);
    grow(next->lamps, old.lamps, next->lampBytes, vertexUsage);
    const auto instanceBytes = next->draws.size() * sizeof(render::Instance);
    if (instanceBytes > old.instances.size) {
        next->instances = Buffer(ctx, instanceBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        storage.grew = true;
    }
    storage.reserved = (next->vertices.buffer ? next->vertices.size : old.vertices.size) +
                       (next->indices.buffer ? next->indices.size : old.indices.size) +
                       (next->baked.buffer ? next->baked.size : old.baked.size) +
                       (next->lamps.buffer ? next->lamps.size : old.lamps.size);
    storage.grew |=
        next->maps.size() > old.maps.size() || next->textures.images.size() > old.textures.images.size();
    // Fixed actors keep their buffers, including any previous positions. Only
    // an editable setup can move or grow its tail, always with separate output.
    skinEdited = quality.skinning && !edit.levelsOnly;
    if (skinEdited && !old.deformation->fits(next->skin)) {
        next->deformation = std::make_unique<Deform>(ctx, config, quality, scene, next->skin);
        storage.skinning = next->deformation->skinBytes();
    } else if (old.deformation)
        storage.skinning = old.deformation->skinBytes();
}

void SceneUpdate::commit() {
    const bool moved =
        next->vertices.buffer || next->indices.buffer || next->baked.buffer || next->lamps.buffer;
    if (uploads.buffer || moved) {
        const auto cmd = context.begin();
        const auto copy = [&](const Buffer& from, const Buffer& to, VkDeviceSize bytes) {
            if (!to.buffer || !bytes)
                return;
            const VkBufferCopy whole{0, 0, bytes};
            vkCmdCopyBuffer(cmd, from.buffer, to.buffer, 1, &whole);
        };
        // Growth preserves the previous device data, including an unchanged
        // skin and elements the caller deliberately left out of this edit.
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const auto order = [&] {
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                 &ready, 0, nullptr, 0, nullptr);
        };
        order();
        copy(old.vertices, next->vertices, old.vertexBytes);
        copy(old.indices, next->indices, old.indexBytes);
        copy(old.baked, next->baked, old.bakedBytes);
        // Promotion must preserve the previous white masks, even for
        // rows modified on the CPU but omitted from this edit.
        if (next->lamps.buffer && old.lampBytes == sizeof(Lamps))
            vkCmdFillBuffer(cmd, next->lamps.buffer, 0, VK_WHOLE_SIZE, UINT32_MAX);
        else
            copy(old.lamps, next->lamps, old.lampBytes);
        if (uploads.buffer && moved)
            order();
        const auto patch = [&](const Buffer& prior, const Buffer& larger, const auto& copies) {
            if (!copies.empty())
                vkCmdCopyBuffer(cmd, uploads.buffer, larger.buffer ? larger.buffer : prior.buffer,
                                uint32_t(copies.size()), copies.data());
        };
        patch(old.vertices, next->vertices, vertexCopies);
        patch(old.indices, next->indices, indexCopies);
        patch(old.baked, next->baked, bakedCopies);
        patch(old.lamps, next->lamps, lampCopies);
        ready.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1,
                             &ready, 0, nullptr, 0, nullptr);
        context.submit();
        context.wait();
    }
    if (!next->vertices.buffer)
        next->vertices = std::move(old.vertices);
    if (!next->indices.buffer)
        next->indices = std::move(old.indices);
    if (!next->baked.buffer)
        next->baked = std::move(old.baked);
    if (!next->lamps.buffer)
        next->lamps = std::move(old.lamps);
    if (!next->instances.buffer)
        next->instances = std::move(old.instances);
    if (!next->deformation) {
        next->deformation = std::move(old.deformation);
        if (skinEdited)
            next->deformation->edited();
    } else if (old.deformation)
        next->deformation->resume(*old.deformation);
}
} // namespace engine::gpu::vk
