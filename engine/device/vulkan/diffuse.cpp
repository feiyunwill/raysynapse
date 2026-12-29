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

DiffusePass::DiffusePass(Context& ctx, const Config& config,
                         std::span<const Buffer, Context::maxFlights> constants, std::string_view airPrefix) {
    const auto d = ctx.device;
    const Slot slots[]{{0, uniform, compute}, {1, storage, compute}, {2, storage, compute}};
    bindings = descriptorLayout(d, std::span(slots).first(airPrefix.empty() ? 2 : 3));
    if (!airPrefix.empty()) {
        constexpr std::array<uint32_t, 16> empty{};
        clearSky = Buffer(ctx, sizeof(empty), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        clearSky.write(empty.data(), sizeof(empty));
    }
    layout = pipelineLayout(d, {bindings});
    constexpr std::array names{"diffuse-seed", "diffuse-step",  "diffuse-return",  "diffuse-filter",
                               "diffuse-wide", "diffuse-field", "diffuse-snapshot"};
    static_assert(names.size() == count);
    for (unsigned i = 0; i < count; ++i) {
        const auto prefix = i == seed || i == wide || i == field ? airPrefix : std::string_view{};
        const auto path = config.shaderDirectory / (std::string(prefix) + names[i] + ".spv");
        kernels[i] = computePipeline(ctx, layout, shader(d, path));
    }
    constexpr unsigned flights = Context::maxFlights;
    pool = descriptorPool(d, flights, {{uniform, flights}, {storage, 2 * flights}});
    for (unsigned k = 0; k < flights; ++k) {
        sets[k] = allocate(d, pool, bindings);
        bindBuffer(d, sets[k], 0, uniform, constants[k]);
    }
}

const Buffer& DiffusePass::prepare(Context& ctx, const DiffuseWork& work, std::span<const uint32_t> words,
                                   VkDeviceSize required, VkDescriptorSet scene, const Buffer* cloudShadow,
                                   const Buffer* skyShares, float skyScale, unsigned flight) {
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
    activeSlot = flight;
    retained[flight].reset();
    // Keep the previous allocation alive until a successful submission and
    // its fence. Drain any in-flight readers before growing the shared buffer.
    next = live;
    if (!live || live->size < required) {
        ctx.wait();
        retained = {};
        constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        next = std::make_shared<Buffer>(ctx, required, usage, Buffer::Placement::local);
    }
    auto& upload = uploads[flight];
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
    shares = nullptr;
    stage(prefix, 0, required);
    if (work.offset) {
        stage(words.subspan(work.offset), work.grid, work.scratch);
        stage(work.triangles, work.destination, work.grid);
        // The CPU words stay contiguous in staging, even though the GPU
        // header follows the persistent probe trees. Keep the CPU copy dry.
        if (cloudShadow && clearSky.buffer) {
            if (work.flagsWord >= words.size())
                throw std::invalid_argument("Invalid Vulkan probe cloud offset");
            const uint32_t flags = words[work.flagsWord] | work.cloudMask;
            upload.write(&flags, sizeof(flags), sizeof(flags) * work.flagsWord);
        }
        if (skyShares && work.distantWord) {
            if (work.distantWord < work.offset || work.distantWord + 16ull > words.size() ||
                work.scaleWord >= words.size() || skyShares->size < 64)
                throw std::invalid_argument("Invalid Vulkan probe sky offset");
            upload.write(&skyScale, sizeof(skyScale), sizeof(skyScale) * work.scaleWord);
            shares = skyShares;
            distant = work.grid + 4ull * (work.distantWord - work.offset);
        }
    }
    const auto set = sets[flight];
    if (clearSky.buffer)
        bindBuffer(ctx.device, set, 2, storage, cloudShadow ? *cloudShadow : clearSky);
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
    vkCmdCopyBuffer(cmd, uploads[activeSlot].buffer, next->buffer, regions, copies.data());
    if (shares) {
        barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
        const VkBufferCopy ambient{0, distant, 64};
        vkCmdCopyBuffer(cmd, shares->buffer, next->buffer, 1, &ambient);
    }
    barrier(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, shaders, shaderAccess);
}

void DiffusePass::encode(VkCommandBuffer cmd, const DiffuseWork& work) const {
    if (!work.offset || work.reuse || !work.cells)
        return;
    const auto set = sets[activeSlot];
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
