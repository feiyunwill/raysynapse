// SPDX-License-Identifier: MIT
#include "sky-graph.hpp"
#include "../cloud-work.hpp"
#include "graphics.hpp"

namespace engine::gpu::vk {
namespace {
using detail::SkyBind;
using detail::SkyFormat;
using detail::SkyItem;
using detail::SkyList;
using detail::SkyPass;
using detail::SkyShape;
using detail::SkyUse;
using detail::clouds::programs;

constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto writing = VK_IMAGE_LAYOUT_GENERAL;
constexpr auto source = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr auto target = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto readers = compute | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;

VkFormat format(SkyFormat f) {
    switch (f) {
    case SkyFormat::half4:
        return hdr;
    case SkyFormat::byte4:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case SkyFormat::byte2:
        return VK_FORMAT_R8G8_UNORM;
    case SkyFormat::single:
        return VK_FORMAT_R32_SFLOAT;
    case SkyFormat::bits2:
        return VK_FORMAT_R32G32_UINT;
    case SkyFormat::bits4:
        return VK_FORMAT_R32G32B32A32_UINT;
    }
    throw std::logic_error("Unknown sky image format");
}

constexpr VkDescriptorType type(const detail::SkyBinding& b) {
    if (b.kind == SkyBind::constants)
        return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    if (b.kind == SkyBind::smooth || b.kind == SkyBind::wrap)
        return VK_DESCRIPTOR_TYPE_SAMPLER;
    if (b.shape == SkyShape::numbers)
        return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    return b.kind == SkyBind::writes ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
}

// Size the descriptor arena from the same layouts as the pipelines.
consteval VkDescriptorPoolSize perSet(VkDescriptorType kind) {
    uint32_t most = 0;
    for (const auto& program : programs) {
        uint32_t count = 0;
        for (const auto& b : program.binds)
            count += type(b) == kind;
        most = std::max(most, count);
    }
    return {kind, most};
}

// Every item starts at zero, including mip levels updated only in later
// frames. Only mark an item initialized once its clear has been submitted.
struct Item {
    SkyItem made;
    Buffer data;
    Image image;
    View array;
    std::vector<View> levels;
    bool initialized{};

    uint32_t layers() const { return made.shape == SkyShape::layers ? made.size.z : 1; }
    VkImageSubresourceRange range(uint32_t mip = SkyUse::ALL) const {
        return mip == SkyUse::ALL
                   ? VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, made.levels, 0, layers()}
                   : VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, layers()};
    }
    VkImageView view(uint32_t mip = SkyUse::ALL) const {
        if (mip != SkyUse::ALL && made.levels > 1)
            return levels.at(mip);
        return array.value ? array.value : image.view;
    }

    Item() = default;
    Item(Context& ctx, const SkyItem& item) : made(item) {
        if (!made.wanted())
            return;
        const auto size = made.size;
        if (made.shape == SkyShape::numbers) {
            if (size.x > ctx.properties.limits.maxStorageBufferRange)
                throw std::invalid_argument("Cloud buffer exceeds Vulkan maxStorageBufferRange");
            data = Buffer(ctx, size.x,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          Buffer::Placement::local);
            return;
        }
        VkImageUsageFlags usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (made.format != SkyFormat::byte2)
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        const bool volume = made.shape == SkyShape::volume;
        image = Image(ctx, {size.x, size.y}, format(made.format), usage, VK_IMAGE_ASPECT_COLOR_BIT,
                      made.levels, layers(), VK_SAMPLE_COUNT_1_BIT, 0, volume ? size.z : 0);
        const auto subview = [&](uint32_t mip) {
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = image.image;
            info.format = image.format;
            info.viewType = volume                           ? VK_IMAGE_VIEW_TYPE_3D
                            : made.shape == SkyShape::layers ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                             : VK_IMAGE_VIEW_TYPE_2D;
            info.subresourceRange = range(mip);
            return View::make(ctx.device, "Create cloud subresource view", vkCreateImageView, &info);
        };
        // Array shaders still need an array view when only one layer remains.
        if (made.shape == SkyShape::layers && layers() == 1)
            array = subview(SkyUse::ALL);
        if (made.levels > 1)
            for (unsigned i = 0; i < made.levels; ++i)
                levels.push_back(subview(i));
    }

    void change(VkCommandBuffer cmd, VkImageLayout from, VkImageLayout to, uint32_t mip) const {
        const auto stage = [](VkImageLayout layout) -> VkPipelineStageFlags {
            if (layout == sampled)
                return readers;
            if (layout == writing)
                return compute;
            if (layout == VK_IMAGE_LAYOUT_UNDEFINED)
                return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            return transfer;
        };
        const auto access = [](VkImageLayout layout) -> VkAccessFlags {
            if (layout == sampled)
                return VK_ACCESS_SHADER_READ_BIT;
            if (layout == writing)
                return VK_ACCESS_SHADER_WRITE_BIT;
            if (layout == source)
                return VK_ACCESS_TRANSFER_READ_BIT;
            if (layout == target)
                return VK_ACCESS_TRANSFER_WRITE_BIT;
            return 0;
        };
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.image = image.image;
        barrier.subresourceRange = range(mip);
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.oldLayout = from;
        barrier.newLayout = to;
        barrier.srcAccessMask = access(from);
        barrier.dstAccessMask = access(to);
        vkCmdPipelineBarrier(cmd, stage(from), stage(to), 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    void clear(VkCommandBuffer cmd) const {
        if (data.buffer) {
            vkCmdFillBuffer(cmd, data.buffer, 0, VK_WHOLE_SIZE, 0);
        } else {
            const VkClearColorValue zero{};
            const auto all = range();
            change(cmd, VK_IMAGE_LAYOUT_UNDEFINED, target, SkyUse::ALL);
            vkCmdClearColorImage(cmd, image.image, target, &zero, 1, &all);
            change(cmd, target, sampled, SkyUse::ALL);
        }
    }
};

// The same storage buffer can be written by adjacent dispatches, copied
// into the next level of a volume or copied to the scene's cloud shadow.
void orderBuffers(VkCommandBuffer cmd) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, transfer | compute, transfer | readers, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

struct Kernel {
    SetLayout bindings;
    Layout layout;
    Program pipeline;
    Kernel() = default;
    Kernel(Context& ctx, const std::filesystem::path& directory, const detail::SkyProgram& program) {
        std::vector<Slot> slots;
        for (const auto& b : program.binds)
            slots.push_back({b.at, type(b), VK_SHADER_STAGE_COMPUTE_BIT});
        const auto device = ctx.device;
        bindings = descriptorLayout(device, slots);
        layout = pipelineLayout(device, {bindings});
        pipeline =
            computePipeline(device, layout, shader(device, directory / (std::string(program.name) + ".spv")));
    }
};
} // namespace

struct SkyGraph::State {
    Context& ctx;
    std::filesystem::path directory;
    Sampler smooth, wrap;
    std::array<VkImageView, detail::CLOUD_GIVEN> given{};
    std::array<Kernel, detail::CLOUD_PASSES> kernels;
    std::vector<Item> items;
    Buffer constants;
    Pool pool;
    size_t capacity{};
    bool recorded{};

    State(Context& context, const Config& config) : ctx(context), directory(config.shaderDirectory) {
        if (!ctx.features.shaderStorageImageExtendedFormats ||
            ctx.properties.limits.maxComputeWorkGroupInvocations < 256)
            throw std::invalid_argument(
                "Vulkan clouds need storage image extended formats and 256 compute invocations");
        smooth = sampler(ctx.device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        wrap = sampler(ctx.device, VK_SAMPLER_ADDRESS_MODE_REPEAT);
    }

    VkImageView view(const SkyUse& use) const {
        const auto image = use.id < given.size() ? given[use.id] : items.at(use.id).view(use.level);
        if (!image)
            throw std::logic_error("Missing image for Vulkan cloud item " + std::to_string(use.id));
        return image;
    }

    void prepare(std::span<const SkyItem> wanted, const SkyList& list) {
        recorded = false;
        size_t sets = 0;
        for (const auto* passes : {&list.before, &list.after})
            for (const auto& pass : *passes) {
                if (pass.program >= programs.size())
                    continue;
                auto& kernel = kernels[pass.program];
                if (!kernel.pipeline.value)
                    kernel = Kernel(ctx, directory, programs[pass.program]);
                ++sets;
            }
        // Each recorded dispatch needs an immutable descriptor set until
        // submission. The shared program table bounds the per-set counts.
        if (sets > capacity) {
            if (sets > UINT32_MAX / 32u)
                throw std::length_error("Too many cloud dispatches");
            const uint32_t n = std::max(16u, uint32_t(sets));
            const auto need = [n](VkDescriptorPoolSize size) {
                size.descriptorCount *= n;
                return size;
            };
            pool = descriptorPool(ctx.device, n,
                                  {need(perSet(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)),
                                   need(perSet(VK_DESCRIPTOR_TYPE_SAMPLER)),
                                   need(perSet(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)),
                                   need(perSet(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)),
                                   need(perSet(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE))});
            capacity = n;
        } else if (pool.value) {
            check(vkResetDescriptorPool(ctx.device, pool, 0), "Reset cloud descriptors");
        }

        items.resize(wanted.size());
        for (size_t i = given.size(); i < items.size(); ++i)
            if (!items[i].made.same(wanted[i])) {
                Item replacement(ctx, wanted[i]);
                std::swap(replacement, items[i]);
            }
        if (!list.constants.empty()) {
            const auto need = list.constants.size() + SkyList::BLOCK;
            if (constants.size < need)
                constants = Buffer(ctx, std::max<size_t>(4096, need),
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            constants.write(list.constants.data(), list.constants.size());
        }
    }

    void copy(VkCommandBuffer cmd, const SkyPass& pass) const {
        const auto from = pass.uses[0], into = pass.uses[1];
        const auto& to = items.at(into.id);
        const auto at = pass.origin, size = pass.groups;
        const bool layers = to.made.shape == SkyShape::layers;
        const VkOffset3D origin{int32_t(at.x), int32_t(at.y), layers ? 0 : int32_t(at.z)};
        const VkExtent3D extent{size.x, size.y, layers ? 1u : size.z};
        const VkImageSubresourceLayers dest{VK_IMAGE_ASPECT_COLOR_BIT, into.level, layers ? at.z : 0u,
                                            layers ? size.z : 1u};
        to.change(cmd, sampled, target, into.level);
        if (pass.program == SkyPass::COPY) {
            const auto& src = items.at(from.id);
            src.change(cmd, sampled, source, from.level);
            VkImageCopy region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, from.level, layers ? pass.layer : 0u,
                                     dest.layerCount};
            region.srcOffset.z = layers ? 0 : int32_t(pass.layer);
            region.dstSubresource = dest;
            region.dstOffset = origin;
            region.extent = extent;
            vkCmdCopyImage(cmd, src.image.image, source, to.image.image, target, 1, &region);
            src.change(cmd, source, sampled, from.level);
        } else {
            const bool fill = pass.program == SkyPass::FILL;
            const auto src = fill ? constants.buffer : items.at(from.id).data.buffer;
            VkBufferImageCopy region{};
            region.bufferOffset = fill ? from.id : 0;
            region.bufferRowLength =
                SkyList::row(size.x, to.made.format) / detail::skyTexelBytes(to.made.format);
            region.bufferImageHeight = size.y;
            region.imageSubresource = dest;
            region.imageOffset = origin;
            region.imageExtent = extent;
            vkCmdCopyBufferToImage(cmd, src, to.image.image, target, 1, &region);
        }
        to.change(cmd, target, sampled, into.level);
    }

    void execute(VkCommandBuffer cmd, const SkyPass& pass) const {
        const auto device = ctx.device;
        const auto& program = programs.at(pass.program);
        const auto& kernel = kernels.at(pass.program);
        const auto set = allocate(device, pool, kernel.bindings);
        for (const auto& b : program.binds) {
            if (b.kind == SkyBind::smooth || b.kind == SkyBind::wrap)
                bindSampler(device, set, b.at, b.kind == SkyBind::smooth ? smooth : wrap);
        }
        bool stores = false;
        detail::skyUses(program, pass, [&](const detail::SkyBinding& b, const SkyUse& use) {
            if (b.kind == SkyBind::constants) {
                bindBuffer(device, set, b.at, type(b), constants, use.id, SkyList::BLOCK);
            } else if (b.shape == SkyShape::numbers) {
                bindBuffer(device, set, b.at, type(b), items.at(use.id).data);
                stores |= b.kind == SkyBind::writes;
            } else if (b.kind == SkyBind::writes) {
                items.at(use.id).change(cmd, sampled, writing, use.level);
                bindStorageImage(device, set, b.at, view(use));
            } else {
                bindTexture(device, set, b.at, view(use));
            }
        });
        if (stores)
            orderBuffers(cmd);
        dispatch(cmd, kernel.layout, kernel.pipeline, set, pass.groups.x, pass.groups.y, pass.groups.z);
        if (stores)
            orderBuffers(cmd);
        detail::skyUses(program, pass, [&](const detail::SkyBinding& b, const SkyUse& use) {
            if (b.kind == SkyBind::writes && b.shape != SkyShape::numbers)
                items.at(use.id).change(cmd, writing, sampled, use.level);
        });
    }
};

SkyGraph::SkyGraph(Context& ctx, const Config& config) : state(std::make_unique<State>(ctx, config)) {}
SkyGraph::~SkyGraph() = default;

void SkyGraph::give(uint32_t id, VkImageView image) {
    state->given.at(id) = image;
}
VkImageView SkyGraph::view(uint32_t id) const {
    return state->view({id});
}
const Buffer& SkyGraph::buffer(uint32_t id) const {
    return state->items.at(id).data;
}

uint64_t SkyGraph::memory() const {
    uint64_t bytes = 0;
    for (const auto& item : state->items)
        bytes += item.made.bytes();
    return bytes;
}

void SkyGraph::begin(std::span<const SkyItem> wanted, const SkyList& list) {
    state->prepare(wanted, list);
}

void SkyGraph::run(VkCommandBuffer cmd, std::span<const SkyPass> passes) {
    if (!state->recorded) {
        bool fills = false;
        for (const auto& item : state->items)
            if (!item.initialized && item.made.wanted()) {
                item.clear(cmd);
                fills |= item.data.buffer != VK_NULL_HANDLE;
            }
        if (fills)
            orderBuffers(cmd);
        state->recorded = true;
    }
    for (const auto& pass : passes) {
        if (pass.program == SkyPass::COPY || pass.program == SkyPass::PLACE || pass.program == SkyPass::FILL)
            state->copy(cmd, pass);
        else
            state->execute(cmd, pass);
    }
}

void SkyGraph::submitted() noexcept {
    if (state->recorded)
        for (auto& item : state->items)
            item.initialized = true;
    state->recorded = false;
}
void SkyGraph::abandoned() noexcept {
    state->recorded = false;
}

} // namespace engine::gpu::vk
