// SPDX-License-Identifier: MIT
#pragma once

#include "../passes/focus-graph.hpp"
#include "scene-pass.hpp"
#include "timing.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::webgpu {
namespace fx = gpu::passes::focus;

class FocusPass {
  public:
    void create(const Device& device, const std::function<wgpu::ShaderModule(const char*)>& load, unsigned slots) {
        if (!device || !load)
            throw std::invalid_argument("WebGPU focus requires a device and shader loader");
        for (unsigned slot = 0; slot < views.size(); ++slot)
            release(slot);
        gpu = device;
        native.domain = session.emplace().domain();
        wgpu::Limits limits;
        if (gpu.GetLimits(&limits) != wgpu::Status::Success)
            throw std::runtime_error("WebGPU focus limits unavailable");
        maxSize = limits.maxTextureDimension2D;
        const auto maximum = limits.maxComputeWorkgroupsPerDimension;
        native.maximum = {maximum, maximum, maximum};
        for (const auto& step : fx::steps) {
            if (step.occurrence != 0)
                continue; // Repeated dispatches share the program and layout.
            auto& program = programs[unsigned(step.kernel)];
            program.layout = layout(step);
            const wgpu::PipelineLayoutDescriptor shape{.bindGroupLayoutCount = 1, .bindGroupLayouts = &program.layout};
            const auto pipeline = gpu.CreatePipelineLayout(&shape);
            const auto shader = step.program();
            const auto module = load(shader.stem);
            if (step.composite()) {
                draw = composite(pipeline, load(fx::vertex.stem), module, shader.entry);
            } else {
                const wgpu::ComputePipelineDescriptor desc{.label = shader.entry, .layout = pipeline,
                                                            .compute = {.module = module, .entryPoint = shader.entry}};
                program.compute = gpu.CreateComputePipeline(&desc);
            }
            native.kernels[unsigned(step.kernel)] = {step.composite() ? id(draw) : id(program.compute), id(program.layout)};
        }
        const wgpu::SamplerDescriptor linear{.magFilter = wgpu::FilterMode::Linear, .minFilter = wgpu::FilterMode::Linear};
        edges = gpu.CreateSampler(&linear);
        native.sampler = id(edges);
        views.resize(slots);
    }
    [[nodiscard]] bool ready() const { return bool(draw); }

    // Borrow one full view and its dedicated texture for this recording.
    struct Input {
        const wgpu::TextureView& view;
        const wgpu::Texture& texture;
    };
    [[nodiscard]] fx::Images encode(const wgpu::Queue& queue, const wgpu::CommandEncoder& encoder, unsigned slot,
                                    const gpu::detail::FocusFrame& frame, Input picture, Input depths,
                                    fx::Images previous, fx::Lease& lease) {
        auto& v = views.at(slot);
        if (!queue || !encoder || !picture.view || !depths.view || !picture.texture || !depths.texture ||
            picture.view.Get() == depths.view.Get() || picture.texture.Get() == depths.texture.Get() ||
            !(frame.size.x >= 1 && frame.size.x <= maxSize && frame.size.y >= 1 && frame.size.y <= maxSize))
            throw std::invalid_argument("Invalid WebGPU focus inputs");
        const glm::uvec2 size(frame.size);
        if (v.size != size)
            allocate(slot, size);

        // A changed frame writes the other uniform buffer. Bind groups for both turns are
        // cached separately from the two alternating histories.
        const bool changed = !v.written || std::memcmp(&v.shown, &frame, sizeof(frame)) != 0;
        const unsigned turn = changed ? (v.turn + 1) % TURNS : v.turn;
        const auto& source = history(v, picture, depths);
        const auto current = [&] {
            fx::Bindings result{.domain = native.domain, .view = slot, .size = v.size};
            for (const auto& step : fx::steps)
                for (auto texture : step.writes)
                    result[texture] = {id(v.images[unsigned(texture)].view), v.generation,
                                       id(v.images[unsigned(texture)].texture)};
            result[fx::Texture::picture] = {id(picture.view), source.generation, id(picture.texture)};
            result[fx::Texture::feedback] = {id(depths.view), source.generation, id(depths.texture)};
            result.constants = {id(v.constants[turn]), v.generation};
            return result;
        };
        const auto live = current();
        v.schedule.prepare(live);
        const auto group = [&](unsigned index) -> const Group& {
            return (fx::steps[index].usesFeedback() ? source.groups : v.groups)[turn][index];
        };
        fx::Tables tables;
        for (const auto& step : fx::steps)
            tables[step.index] = &group(step.index).table;
        fx::Recording recording(v.schedule, live, native, tables, previous, lease);

        // Seal every imported descriptor before writing constants. WebGPU can
        // keep the dispatches in one pass, with a usage scope per dispatch.
        wgpu::ComputePassEncoder pass;
        const auto dispatch = [&](const gpu::rhi::Dispatch& command) {
            if (!pass) {
                if (changed) {
                    queue.WriteBuffer(v.constants[turn], 0, &frame, sizeof(frame));
                    v.turn = turn;
                    v.shown = frame;
                    v.written = true;
                }
                pass = beginPass(encoder, wgpu::ComputePassDescriptor{.label = "Focus layers"});
            }
            pass.SetPipeline(programs[command.pipeline.handle.id.slot].compute);
            pass.SetBindGroup(0, group(command.table.handle.id.slot).set);
            pass.DispatchWorkgroups(command.groups.x, command.groups.y, command.groups.z);
        };
        const auto blend = [&](const fx::Composite& command) {
            pass.End();
            const wgpu::RenderPassColorAttachment color{.view = source.picture, .loadOp = wgpu::LoadOp::Load,
                                                         .storeOp = wgpu::StoreOp::Store};
            const wgpu::RenderPassDescriptor desc{.label = "Focus blur", .colorAttachmentCount = 1, .colorAttachments = &color};
            auto over = beginPass(encoder, desc);
            over.SetPipeline(draw);
            over.SetBindGroup(0, group(command.table.table.handle.id.slot).set);
            over.Draw(3);
            over.End();
        };
        recording.encode(dispatch, blend);
        return source.images;
    }

    void release(unsigned slot) {
        auto& v = views.at(slot);
        for (auto& image : v.images)
            if (image.texture)
                image.texture.Destroy();
        for (const auto& own : v.constants)
            if (own)
                own.Destroy();
        // Preserve the graph order. The next encode must prepare the replacement bindings.
        auto order = std::move(v.schedule);
        v = {};
        v.schedule = std::move(order);
    }

  private:
    static constexpr unsigned TURNS = 2, SOURCES = 2;
    struct Group {
        wgpu::BindGroup set;
        fx::Table table;
    };
    using Groups = std::array<std::array<Group, fx::steps.size()>, TURNS>;
    struct Program {
        wgpu::BindGroupLayout layout;
        wgpu::ComputePipeline compute;
    };
    struct Source {
        wgpu::TextureView picture, depths;
        fx::Images images{};
        unsigned generation = 0;
        Groups groups;
    };
    struct View {
        glm::uvec2 size{};
        unsigned generation = 0, turn = 0, nextSource = 0;
        std::array<Image, fx::textureCount> images;
        std::array<wgpu::Buffer, TURNS> constants;
        Groups groups;
        std::array<Source, SOURCES> sources;
        gpu::detail::FocusFrame shown{};
        bool written = false;
        fx::Schedule schedule;
    };

    static std::uint64_t id(const auto& object) { return reinterpret_cast<std::uintptr_t>(object.Get()); }
    unsigned generation() { return session->issue(native.domain); }
    static wgpu::TextureFormat format(fx::Texture texture) {
        return fx::integer(texture) ? wgpu::TextureFormat::RGBA16Uint : HDR;
    }
    static void textures(const fx::Step& step, auto&& add) {
        for (unsigned slot = fx::firstRead; auto texture : step.reads)
            add(slot++, texture, false);
        for (unsigned slot = fx::firstWrite; auto texture : step.writes)
            add(slot++, texture, true);
    }
    wgpu::BindGroupLayout layout(const fx::Step& step) const {
        using namespace wgpu;
        const auto visibility = step.composite() ? FRAGMENT : ShaderStage::Compute;
        std::array<BindGroupLayoutEntry, fx::samplerSlot + 1> entries{};
        unsigned count = 0;
        entries[count++] = uniform(fx::frameSlot, visibility);
        textures(step, [&](unsigned slot, fx::Texture texture, bool write) {
            auto& entry = entries[count++];
            entry.binding = slot;
            entry.visibility = visibility;
            if (write) {
                entry.storageTexture = {.access = StorageTextureAccess::WriteOnly, .format = format(texture)};
            } else {
                entry.texture = {.sampleType = fx::integer(texture) ? TextureSampleType::Uint : TextureSampleType::Float,
                                 .viewDimension = step.composite() ? TextureViewDimension::e2D : TextureViewDimension::Undefined};
            }
        });
        entries[count++] = {.binding = fx::samplerSlot, .visibility = visibility, .sampler = {.type = SamplerBindingType::Filtering}};
        const BindGroupLayoutDescriptor desc{.entryCount = count, .entries = entries.data()};
        return gpu.CreateBindGroupLayout(&desc);
    }
    wgpu::RenderPipeline composite(const wgpu::PipelineLayout& pipeline, const wgpu::ShaderModule& vertex,
                                   const wgpu::ShaderModule& pixels, const char* entry) const {
        using namespace wgpu;
        const BlendComponent over{.operation = BlendOperation::Add, .srcFactor = BlendFactor::One,
                                  .dstFactor = BlendFactor::OneMinusSrcAlpha};
        const BlendState blend{.color = over, .alpha = over};
        const ColorTargetState target{.format = HDR, .blend = &blend,
                                      .writeMask = ColorWriteMask::Red | ColorWriteMask::Green | ColorWriteMask::Blue};
        const FragmentState fragment{.module = pixels, .entryPoint = entry, .targetCount = 1, .targets = &target};
        const RenderPipelineDescriptor desc{
            .label = "Focus blur",
            .layout = pipeline,
            .vertex = {.module = vertex, .entryPoint = fx::vertex.entry},
            .primitive = {.topology = PrimitiveTopology::TriangleList, .cullMode = CullMode::None},
            .fragment = &fragment};
        return gpu.CreateRenderPipeline(&desc);
    }

    void bindGroups(View& v, Source* source) const {
        auto& groups = source ? source->groups : v.groups;
        for (const auto& step : fx::steps) {
            if (step.usesFeedback() != bool(source))
                continue;
            std::array<wgpu::BindGroupEntry, fx::samplerSlot + 1> entries{};
            fx::Table table;
            table.layout = id(programs[unsigned(step.kernel)].layout);
            table.generation = source ? source->generation : v.generation;
            table.slots[fx::samplerSlot] = {id(edges), 1};
            unsigned count = 1;
            textures(step, [&](unsigned slot, fx::Texture texture, bool) {
                const auto* view = &v.images[unsigned(texture)].view;
                if (source && texture == fx::Texture::picture)
                    view = &source->picture;
                if (source && texture == fx::Texture::feedback)
                    view = &source->depths;
                if (!*view)
                    throw std::runtime_error("Missing WebGPU focus view");
                entries[count++] = bind(slot, *view);
                const bool external = texture == fx::Texture::picture || texture == fx::Texture::feedback;
                const auto storage = texture == fx::Texture::picture    ? source->images.picture
                                   : texture == fx::Texture::feedback ? source->images.feedback
                                                                      : id(v.images[unsigned(texture)].texture);
                table.slots[slot] = {id(*view), external ? source->generation : v.generation, storage};
            });
            entries[count++] = bind(fx::samplerSlot, edges);
            const wgpu::BindGroupDescriptor desc{.layout = programs[unsigned(step.kernel)].layout,
                                                  .entryCount = count, .entries = entries.data()};
            for (unsigned turn = 0; turn < TURNS; ++turn) {
                entries[0] = bind(fx::frameSlot, v.constants[turn]);
                auto& group = groups[turn][step.index];
                group.set = gpu.CreateBindGroup(&desc);
                if (!group.set)
                    throw std::runtime_error("Missing WebGPU focus bind group");
                table.object = id(group.set);
                table.slots[fx::frameSlot] = {id(v.constants[turn]), v.generation};
                group.table = table;
            }
        }
    }
    const Source& history(View& v, Input picture, Input depths) {
        for (const auto& source : v.sources)
            if (source.picture.Get() == picture.view.Get() && source.depths.Get() == depths.view.Get())
                return source;
        Source made{picture.view, depths.view, {id(picture.texture), id(depths.texture)}, generation(), {}};
        bindGroups(v, &made);
        auto& next = v.sources[v.nextSource];
        v.nextSource = (v.nextSource + 1) % SOURCES;
        next = std::move(made);
        return next;
    }
    void allocate(unsigned slot, glm::uvec2 size) {
        release(slot);
        auto& v = views.at(slot);
        v.generation = generation();
        const auto sizes = gpu::detail::focusSizes(size.x, size.y);
        for (const auto& step : fx::steps)
            for (auto texture : step.writes) {
                const auto extent = fx::extent(texture, sizes, size);
                const wgpu::TextureDescriptor desc{
                    .label = fx::label(texture),
                    .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding,
                    .dimension = wgpu::TextureDimension::e2D,
                    .size = {extent.x, extent.y, 1},
                    .format = format(texture)};
                auto& image = v.images[unsigned(texture)];
                image.texture = gpu.CreateTexture(&desc);
                if (!image.texture)
                    throw std::runtime_error("Missing WebGPU focus texture");
                image.view = image.texture.CreateView();
            }
        const wgpu::BufferDescriptor constants{.label = "Focus constants", .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
                                               .size = sizeof(gpu::detail::FocusFrame)};
        for (auto& frame : v.constants) {
            frame = gpu.CreateBuffer(&constants);
            if (!frame)
                throw std::runtime_error("Missing WebGPU focus constants");
        }
        bindGroups(v, nullptr);
        v.size = size;
    }

    Device gpu;
    fx::Programs native;
    std::optional<gpu::rhi::Session> session;
    unsigned maxSize = 0;
    std::array<Program, fx::programs.size()> programs;
    wgpu::RenderPipeline draw;
    wgpu::Sampler edges;
    std::vector<View> views;
};

} // namespace engine::webgpu
