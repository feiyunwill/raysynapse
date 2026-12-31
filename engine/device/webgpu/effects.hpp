// SPDX-License-Identifier: MIT
#pragma once

#include "../rhi/effects.hpp"
#include "scene-pass.hpp"
#include "timing.hpp"
#include <functional>
#include <utility>
#include <vector>

namespace engine::webgpu {

[[nodiscard]] inline wgpu::Sampler linearSampler(const wgpu::Device& device, gpu::rhi::Edge edge) {
    const auto address = edge == gpu::rhi::Edge::mirror ? wgpu::AddressMode::MirrorRepeat : wgpu::AddressMode::ClampToEdge;
    const wgpu::SamplerDescriptor desc{.addressModeU = address,
                                       .addressModeV = address,
                                       .magFilter = wgpu::FilterMode::Linear,
                                       .minFilter = wgpu::FilterMode::Linear};
    return device.CreateSampler(&desc);
}

// Effects that are written once, in a browser. The browser orders the work and keeps what submitted work reads.
class EffectContext {
    static constexpr unsigned STRIDE = 256; // The largest offset alignment that a device may ask for.

  public:
    using Modules = std::function<wgpu::ShaderModule(const char* file)>;
    struct Kernel {
        wgpu::BindGroupLayout bindings;
        wgpu::ComputePipeline program;
        wgpu::Sampler sampler;
        std::vector<gpu::rhi::Slot> slots;
        unsigned constantBytes = 0;
    };
    // Frees its memory at once and not when the browser collects it.
    struct Image {
        wgpu::Texture texture;
        wgpu::TextureView view;
        Image() = default;
        Image(Image&& other) noexcept { swap(other); }
        Image& operator=(Image&& other) noexcept {
            Image(std::move(other)).swap(*this);
            return *this;
        }
        ~Image() {
            if (texture)
                texture.Destroy();
        }

      private:
        void swap(Image& other) noexcept {
            std::swap(texture, other.texture);
            std::swap(view, other.view);
        }
    };
    struct Source {
        wgpu::TextureView view;
        bool operator==(const Source& other) const { return view.Get() == other.view.Get(); }
    };
    class Tables {
      public:
        Tables() = default;
        Tables(Tables&& other) noexcept { swap(other); }
        Tables& operator=(Tables&& other) noexcept {
            Tables(std::move(other)).swap(*this);
            return *this;
        }
        ~Tables() {
            if (constants)
                constants.Destroy();
        }

      private:
        friend class EffectContext;
        void swap(Tables& other) noexcept {
            std::swap(constants, other.constants);
            groups.swap(other.groups);
        }
        wgpu::Buffer constants;
        std::vector<wgpu::BindGroup> groups;
    };

    class Recorder {
      public:
        explicit Recorder(const wgpu::CommandEncoder& commands) : encoder(commands) {}
        void begin(const char* label) {
            pass = beginPass(encoder, wgpu::ComputePassDescriptor{.label = label});
            program = nullptr;
        }
        void dispatch(const Kernel& kernel, const Tables& tables, unsigned index, std::span<const Image* const>,
                      gpu::rhi::Groups groups) {
            if (std::exchange(program, kernel.program.Get()) != kernel.program.Get())
                pass.SetPipeline(kernel.program);
            pass.SetBindGroup(0, tables.groups[index]);
            pass.DispatchWorkgroups(groups.x, groups.y, groups.z);
        }
        void end() {
            pass.End();
            pass = nullptr;
        }

      private:
        const wgpu::CommandEncoder& encoder;
        wgpu::ComputePassEncoder pass;
        WGPUComputePipeline program = nullptr;
    };

    EffectContext(const wgpu::Device& owner, Modules source) : device(owner), modules(std::move(source)) {}

    [[nodiscard]] Kernel kernel(const gpu::rhi::KernelDesc& desc) {
        using namespace wgpu;
        using enum gpu::rhi::BindingAccess;
        constexpr auto compute = ShaderStage::Compute;
        Kernel made;
        made.slots.assign(desc.slots.begin(), desc.slots.end());
        made.constantBytes = desc.constantBytes;
        std::vector<BindGroupLayoutEntry> entries;
        for (const auto& slot : desc.slots) {
            BindGroupLayoutEntry entry{.binding = slot.number, .visibility = compute};
            if (slot.access == uniform)
                entry.buffer = {.type = BufferBindingType::Uniform};
            else if (slot.access == sample)
                entry.texture = {.sampleType = TextureSampleType::Float};
            else if (slot.access == store)
                entry.storageTexture = {.access = StorageTextureAccess::WriteOnly,
                                        .format = native(slot.format)};
            else if (slot.access == gpu::rhi::BindingAccess::sampler) {
                entry.sampler = {.type = SamplerBindingType::Filtering};
                made.sampler = linearSampler(device, desc.edge);
            } else
                throw std::invalid_argument("Unknown binding of an effect");
            entries.push_back(entry);
        }
        const BindGroupLayoutDescriptor shape{.label = desc.label, .entryCount = entries.size(), .entries = entries.data()};
        made.bindings = device.CreateBindGroupLayout(&shape);
        const PipelineLayoutDescriptor layoutDesc{.bindGroupLayoutCount = 1, .bindGroupLayouts = &made.bindings};
        const auto layout = device.CreatePipelineLayout(&layoutDesc);
        const ComputePipelineDescriptor program{.label = desc.label, .layout = layout,
                                                .compute = {.module = modules(desc.file), .entryPoint = desc.entry}};
        made.program = device.CreateComputePipeline(&program);
        return made;
    }
    [[nodiscard]] Image image(gpu::rhi::Extent size, gpu::rhi::Format format, const char* label) {
        const wgpu::TextureDescriptor desc{.label = label,
                                           .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding,
                                           .dimension = wgpu::TextureDimension::e2D,
                                           .size = {size.width, size.height, 1},
                                           .format = native(format)};
        Image made;
        made.texture = device.CreateTexture(&desc);
        made.view = made.texture.CreateView();
        return made;
    }
    [[nodiscard]] Source source(const Image& image) const { return {image.view}; }
    [[nodiscard]] Tables tables(const gpu::rhi::TableBudget& budget) {
        if (budget.constantBytes > STRIDE)
            throw std::invalid_argument("The constants of an effect exceed 256 bytes");
        Tables made;
        made.groups.resize(budget.tables);
        if (budget.constantBytes) {
            const wgpu::BufferDescriptor desc{.label = "Constants of an effect",
                                              .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
                                              .size = std::uint64_t(budget.tables) * STRIDE};
            made.constants = device.CreateBuffer(&desc);
        }
        return made;
    }
    void fill(Tables& tables, unsigned index, const Kernel& kernel, std::span<const std::byte> constants,
              std::span<const Source> reads, std::span<const Image* const> writes) {
        if (index >= tables.groups.size() || constants.size() != kernel.constantBytes ||
            (!constants.empty() && !tables.constants))
            throw std::invalid_argument("A binding table does not match its kernel");
        if (!constants.empty())
            device.GetQueue().WriteBuffer(tables.constants, std::uint64_t(index) * STRIDE, constants.data(), constants.size());
        std::vector<wgpu::BindGroupEntry> entries;
        std::size_t read = 0, written = 0;
        for (const auto& slot : kernel.slots) {
            using enum gpu::rhi::BindingAccess;
            if (slot.access == uniform) {
                auto slice = bind(slot.number, tables.constants);
                slice.offset = std::uint64_t(index) * STRIDE;
                slice.size = constants.size();
                entries.push_back(slice);
            } else if (slot.access == gpu::rhi::BindingAccess::sampler)
                entries.push_back(bind(slot.number, kernel.sampler));
            else if (slot.access == sample && read < reads.size())
                entries.push_back(bind(slot.number, reads[read++].view));
            else if (slot.access == store && written < writes.size())
                entries.push_back(bind(slot.number, writes[written++]->view));
            else
                throw std::invalid_argument("A binding table does not match its kernel");
        }
        if (read != reads.size() || written != writes.size())
            throw std::invalid_argument("A binding table does not match its kernel");
        const wgpu::BindGroupDescriptor desc{.layout = kernel.bindings, .entryCount = entries.size(), .entries = entries.data()};
        tables.groups[index] = device.CreateBindGroup(&desc);
    }
    void idle() {}

  private:
    [[nodiscard]] static wgpu::TextureFormat native(gpu::rhi::Format format) {
        switch (format) {
        case gpu::rhi::Format::rgba16f: return HDR;
        case gpu::rhi::Format::none: break;
        }
        throw std::invalid_argument("Unknown image format of an effect");
    }
    wgpu::Device device;
    Modules modules;
};

} // namespace engine::webgpu
