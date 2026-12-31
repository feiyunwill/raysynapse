// SPDX-License-Identifier: MIT
#pragma once

#include "../rhi/effects.hpp"
#include "graphics.hpp"
#include <algorithm>
#include <string>
#include <vector>

namespace engine::gpu::vk {

// Effects that are written once, on Vulkan. Tables that live together share a descriptor pool and one buffer for
// their constants.
class EffectContext {
  public:
    struct Kernel {
        SetLayout bindings;
        Layout layout;
        Program program;
        Sampler sampler;
        std::vector<rhi::Slot> slots;
        VkDeviceSize constantBytes = 0;
    };
    using Image = vk::Image;
    struct Source {
        VkImageView view{};
        bool operator==(const Source&) const = default;
    };
    class Tables {
        friend class EffectContext;
        Pool pool;
        Buffer constants;
        VkDeviceSize stride = 0;
        std::vector<VkDescriptorSet> sets;
    };

    class Recorder {
      public:
        explicit Recorder(VkCommandBuffer commands) : cmd(commands) {}
        void begin(const char*) {}
        void dispatch(const Kernel& kernel, const Tables& tables, unsigned index, std::span<const Image* const> writes,
                      rhi::Groups groups) {
            for (const auto* image : writes)
                storageTransition(cmd, image->image, true);
            vk::dispatch(cmd, kernel.layout, kernel.program, tables.sets[index], groups.x, groups.y, groups.z);
            for (const auto* image : writes)
                storageTransition(cmd, image->image, false);
        }
        void end() {}

      private:
        VkCommandBuffer cmd;
    };

    EffectContext(Context& owner, std::filesystem::path shaders) : context(owner), directory(std::move(shaders)) {}

    [[nodiscard]] Kernel kernel(const rhi::KernelDesc& desc) {
        const auto d = context.device;
        Kernel made;
        made.slots.assign(desc.slots.begin(), desc.slots.end());
        made.constantBytes = desc.constantBytes;
        std::vector<Slot> slots;
        for (const auto& slot : desc.slots) {
            slots.push_back({slot.number, type(slot.access), VK_SHADER_STAGE_COMPUTE_BIT});
            if (slot.access == rhi::BindingAccess::sampler)
                made.sampler = sampler(d, desc.edge == rhi::Edge::mirror ? VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
                                                                        : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        }
        made.bindings = descriptorLayout(d, slots);
        made.layout = pipelineLayout(d, {made.bindings});
        made.program = computePipeline(context, made.layout, shader(d, directory / (std::string(desc.file) + ".spv")));
        return made;
    }
    [[nodiscard]] Image image(rhi::Extent size, rhi::Format format, const char*) {
        return Image(context, {size.width, size.height}, native(format), VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    }
    [[nodiscard]] Source source(const Image& image) const { return {image.view}; }
    [[nodiscard]] Tables tables(const rhi::TableBudget& budget) {
        Tables made;
        const auto n = budget.tables;
        made.sets.resize(n);
        // A pool must not name a type with a count of zero.
        made.pool = descriptorPool(context.device, n,
                                   {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, n},
                                    {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, (std::max)(1u, n * budget.reads)},
                                    {VK_DESCRIPTOR_TYPE_SAMPLER, n},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (std::max)(1u, n * budget.writes)}});
        if (budget.constantBytes) {
            const auto step = (std::max)(VkDeviceSize(1), context.properties.limits.minUniformBufferOffsetAlignment);
            made.stride = (budget.constantBytes + step - 1) / step * step;
            made.constants = Buffer(context, n * made.stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        }
        return made;
    }
    void fill(Tables& tables, unsigned index, const Kernel& kernel, std::span<const std::byte> constants,
              std::span<const Source> reads, std::span<const Image* const> writes) {
        if (index >= tables.sets.size() || constants.size() != kernel.constantBytes || constants.size() > tables.stride)
            throw std::invalid_argument("A binding table does not match its kernel");
        const auto d = context.device;
        auto& set = tables.sets[index];
        if (!set)
            set = allocate(d, tables.pool, kernel.bindings);
        if (!constants.empty())
            tables.constants.write(constants.data(), constants.size(), std::size_t(index * tables.stride));
        std::size_t read = 0, written = 0;
        for (const auto& slot : kernel.slots) {
            using enum rhi::BindingAccess;
            if (slot.access == uniform)
                bindBuffer(d, set, slot.number, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, tables.constants, index * tables.stride,
                           constants.size());
            else if (slot.access == rhi::BindingAccess::sampler)
                bindSampler(d, set, slot.number, kernel.sampler);
            else if (slot.access == sample && read < reads.size())
                bindTexture(d, set, slot.number, reads[read++].view);
            else if (slot.access == store && written < writes.size())
                bindStorageImage(d, set, slot.number, writes[written++]->view);
            else
                throw std::invalid_argument("A binding table does not match its kernel");
        }
        if (read != reads.size() || written != writes.size())
            throw std::invalid_argument("A binding table does not match its kernel");
    }
    void idle() { context.wait(); }

  private:
    [[nodiscard]] static VkDescriptorType type(rhi::BindingAccess access) {
        using enum rhi::BindingAccess;
        switch (access) {
        case uniform: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case sample: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case store: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case rhi::BindingAccess::sampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
        default: throw std::invalid_argument("Unknown binding of an effect");
        }
    }
    [[nodiscard]] static VkFormat native(rhi::Format format) {
        switch (format) {
        case rhi::Format::rgba16f: return hdr;
        case rhi::Format::none: break;
        }
        throw std::invalid_argument("Unknown image format of an effect");
    }
    Context& context;
    std::filesystem::path directory;
};

} // namespace engine::gpu::vk
