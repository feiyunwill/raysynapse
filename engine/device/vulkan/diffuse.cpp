// SPDX-License-Identifier: MIT
#include "diffuse.hpp"
#include "../transport.hpp"
#include <bit>

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto shaders = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
constexpr auto shaderAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags writes, VkPipelineStageFlags dst,
             VkAccessFlags access) {
    const VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
}
} // namespace

DiffusePass::DiffusePass(Context& ctx, const Config& config, const Buffer& constants) {
    const auto d = ctx.device;
    bindings = descriptorLayout(d, {{0, uniform, compute}, {1, storage, compute}});
    layout = pipelineLayout(d, {bindings});
    constexpr std::array names{"diffuse-seed", "diffuse-step",  "diffuse-return",  "diffuse-filter",
                               "diffuse-wide", "diffuse-field", "diffuse-snapshot"};
    static_assert(names.size() == count);
    for (unsigned i = 0; i < count; ++i) {
        const auto path = config.shaderDirectory / (std::string(names[i]) + ".spv");
        kernels[i] = computePipeline(d, layout, shader(d, path));
    }
    pool = descriptorPool(d, 1, {{uniform, 1}, {storage, 1}});
    set = allocate(d, pool, bindings);
    bindBuffer(d, set, 0, uniform, constants);
}

const Buffer& DiffusePass::prepare(Context& ctx, const DiffuseWork& work, std::span<const uint32_t> words,
                                   VkDeviceSize required, VkDescriptorSet scene) {
    constexpr std::array<uint32_t, 4> none{};
    if (words.empty())
        words = none;
    const auto& limits = ctx.properties.limits;
    if (work.offset > words.size())
        throw std::invalid_argument("Invalid Vulkan diffuse grid offset");
    const auto prefix = work.offset ? words.first(work.offset) : words;
    if (prefix.size_bytes() > render::lights::MAX_BYTES)
        throw std::length_error("Vulkan local lights exceed their reserved space");
    required = (std::max)(required, VkDeviceSize(prefix.size_bytes()));
    if (work.offset) {
        const auto groups = work.rounds || work.wide ? work.cells : (work.cells + 63) / 64;
        if (groups > limits.maxComputeWorkGroupCount[0])
            throw std::length_error("Diffuse grid exceeds the Vulkan compute dispatch limit");
        const auto scratch = work.rounds ? detail::probeSnapshotBytes(work.cells) : 0;
        required = (std::max)(required, VkDeviceSize(work.scratch + scratch));
    }
    detail::requireBuffer(required, limits.maxStorageBufferRange, "Vulkan lights and diffuse grid");
    // Keep the previous allocation alive until a successful submission and
    // its fence. This includes the case where presentation aborts recording.
    next = live;
    if (!live || live->size < required) {
        constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        next = std::make_shared<Buffer>(ctx, required, usage, Buffer::Placement::local);
    }
    const auto bytes = words.size_bytes() + work.triangles.size_bytes();
    if (bytes > upload.size)
        upload = Buffer(ctx, std::bit_ceil(bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    regions = 0;
    size_t cursor = 0;
    const auto stage = [&](std::span<const uint32_t> data, VkDeviceSize destination, VkDeviceSize end) {
        if (data.empty())
            return;
        const auto length = data.size_bytes();
        if (destination > end || length > end - destination)
            throw std::length_error("Vulkan diffuse upload exceeds its reservation");
        upload.write(data.data(), length, cursor);
        copies[regions++] = {cursor, destination, length};
        cursor += length;
    };
    stage(prefix, 0, required);
    if (work.offset) {
        stage(words.subspan(work.offset), work.grid, work.scratch);
        stage(work.triangles, work.destination, work.grid);
    }
    bindBuffer(ctx.device, set, 1, storage, *next);
    bindBuffer(ctx.device, scene, 5, storage, *next);
    return *next;
}

void DiffusePass::uploadLights(VkCommandBuffer cmd) const {
    if (live)
        barrier(cmd, shaders | transfer, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                shaders | transfer,
                shaderAccess | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    if (next != live) {
        const auto kept = live ? live->size : 0;
        if (kept) {
            const VkBufferCopy prefix{0, 0, kept};
            vkCmdCopyBuffer(cmd, live->buffer, next->buffer, 1, &prefix);
        }
        // Never let an uninitialised probe key claim a hit on the first frame.
        vkCmdFillBuffer(cmd, next->buffer, kept, next->size - kept, 0);
        barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    vkCmdCopyBuffer(cmd, upload.buffer, next->buffer, regions, copies.data());
    barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, shaders, shaderAccess);
}

void DiffusePass::encode(VkCommandBuffer cmd, const DiffuseWork& work) const {
    if (!work.offset || work.reuse || !work.cells)
        return;
    const auto run = [&](Kernel kernel) {
        const auto groups = kernel >= wide ? work.cells : (work.cells + 63) / 64;
        dispatch(cmd, layout, kernels[kernel], set, groups, 1);
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, shaders, shaderAccess);
    };
    if (work.rounds) {
        for (unsigned i = 0; i < work.rounds; ++i) {
            run(snapshot);
            run(field);
        }
    } else {
        run(work.wide ? wide : seed);
        for (unsigned i = 0; i < 2; ++i) {
            run(step);
            run(back);
        }
        run(smooth);
    }
}
} // namespace engine::gpu::vk
