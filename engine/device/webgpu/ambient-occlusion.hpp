#pragma once
// Ambient occlusion of the WebGPU Pipeline, with Quality::ambientOcclusion only. Mirrors
// d3d12/ambient-occlusion.hpp. Normally the camera reads the preceding field.
// A cold point trace instead uses prepass depth and the same camera pass reads
// it through its own copy of the scene bind group. See docs/ambient-occlusion.md.

#include "scene-pass.hpp"
#include "../passes/occlusion.hpp"
#include "submission-check.hpp"
#include "../output.hpp"
#include "timing.hpp"
#include <functional>
#include <vector>

namespace engine::webgpu {

class OcclusionPass {
  public:
    static constexpr unsigned SLOTS = 1 + unsigned(gpu::maxTargets); // Window, then each render target.

    void create(const Device& device, const wgpu::ShaderModule& horizonModule,
                const wgpu::ShaderModule& filterModule, const wgpu::ShaderModule& tracedModule,
                const std::array<wgpu::ShaderModule, 3>& pointModules, unsigned samples, bool underClouds) {
        using namespace wgpu;
        gpu = device;
        const auto compute = ShaderStage::Compute;
        const auto texture = [&](unsigned id) {
            return BindGroupLayoutEntry{.binding = id, .visibility = compute,
                                        .texture = {.sampleType = TextureSampleType::UnfilterableFloat,
                                                    .multisampled = samples > 1}};
        };
        const auto buffer = [&](unsigned id, BufferBindingType type) {
            return BindGroupLayoutEntry{.binding = id, .visibility = compute, .buffer = {.type = type}};
        };
        // The last one only for programs that know the clouds of an open sky.
        const std::array entries{uniform(0, compute), texture(1), texture(2), buffer(3, BufferBindingType::Storage),
                                 buffer(4, BufferBindingType::ReadOnlyStorage), buffer(5, BufferBindingType::Storage),
                                 buffer(6, BufferBindingType::ReadOnlyStorage),
                                 BindGroupLayoutEntry{.binding = 7, .visibility = compute,
                                                      .sampler = {.type = SamplerBindingType::NonFiltering}},
                                 buffer(8, BufferBindingType::ReadOnlyStorage)};
        const BindGroupLayoutDescriptor shape{.entryCount = entries.size() - !underClouds, .entries = entries.data()};
        layout = gpu.CreateBindGroupLayout(&shape);
        const PipelineLayoutDescriptor pipelineShape{.bindGroupLayoutCount = 1, .bindGroupLayouts = &layout};
        const auto pipelines = gpu.CreatePipelineLayout(&pipelineShape);
        const ComputePipelineDescriptor horizonDesc{.layout = pipelines,
                                                    .compute = {.module = horizonModule, .entryPoint = "horizonPass"}};
        horizon = gpu.CreateComputePipeline(&horizonDesc);
        if (tracedModule) {
            const ComputePipelineDescriptor tracedDesc{.layout = pipelines,
                                                       .compute = {.module = tracedModule, .entryPoint = "horizonPass"}};
            traced = gpu.CreateComputePipeline(&tracedDesc);
            constexpr std::array entry{"horizonPass", "smoothPass", "filterPass"};
            for (unsigned i = 0; i < atPoints.size(); ++i) {
                const ComputePipelineDescriptor desc{.layout = pipelines,
                                                     .compute = {.module = pointModules[i], .entryPoint = entry[i]}};
                atPoints[i] = gpu.CreateComputePipeline(&desc);
            }
        }
        const ComputePipelineDescriptor filterDesc{.layout = pipelines,
                                                   .compute = {.module = filterModule, .entryPoint = "filterPass"}};
        filter = gpu.CreateComputePipeline(&filterDesc);
        const BufferDescriptor frames{.label = "Ambient occlusion", .usage = BufferUsage::Uniform | BufferUsage::CopyDst, .size = 256 * SLOTS};
        constants = gpu.CreateBuffer(&frames);
        // Bound in place of a field while a view has none. Never read: the strength is zero.
        const BufferDescriptor none{.label = "Ambient occlusion", .usage = BufferUsage::Storage, .size = 16};
        empty = gpu.CreateBuffer(&none);
        const SamplerDescriptor point{}; // Nearest, clamped to the edge.
        nearest = gpu.CreateSampler(&point);
        views.resize(SLOTS);
    }
    [[nodiscard]] bool ready() const { return bool(horizon); }
    [[nodiscard]] const wgpu::Buffer& unused() const { return empty; }

    // Only scratch can grow at the same size, preserving both fields and their shading groups.
    glm::vec4 prepare(unsigned slot, unsigned width, unsigned height, const gpu::AmbientOcclusion& settings, bool cut,
                      bool reset, const gpu::detail::OcclusionCamera& camera, bool accumulate,
                      const gpu::passes::occlusion::Choice& choice) {
        auto& view = views.at(slot);
        allocation.check("Failed to allocate ambient occlusion buffers. Recreate the pipeline");
        if (choice.source != gpu::passes::occlusion::Source::field) {
            work = {};
            return glm::vec4(0);
        }
        const gpu::passes::occlusion::Layout size(width, height, choice.rays);
        const auto allocate = [&](uint64_t bytes, bool) {
            const wgpu::BufferDescriptor desc{.label = "Ambient occlusion", .usage = wgpu::BufferUsage::Storage,
                                              .size = bytes};
            wgpu::Buffer buffer;
            allocation.observe(gpu, [&] { buffer = gpu.CreateBuffer(&desc); });
            return buffer;
        };
        const bool resize = size.view != view.extent;
        if (view.reserve(size, allocate, [](const wgpu::Buffer& buffer) {
                return gpu::passes::occlusion::Buffer{reinterpret_cast<std::uintptr_t>(buffer.Get()),
                                                       buffer ? buffer.GetSize() : 0};
            }, [&](const wgpu::Buffer& buffer) { gpu.retire(buffer); })) {
            view.passes = {}; // Both ping-pong bind groups name the old scratch buffer.
            if (resize)
                view.shading = {};
        }
        work = {size, view.track, settings, cut, reset, camera, accumulate, choice.early};
        return work.constant();
    }
    [[nodiscard]] bool current() const { return work.step.current; }
    [[nodiscard]] bool running() const { return work.step.run; }
    [[nodiscard]] const auto& pending() const { return work; }
    void submitted(unsigned slot) { work.submitted(views.at(slot).track); }

    unsigned readIndex() const { return work.step.cameraField(); }
    const wgpu::Buffer& readField(unsigned slot) const { return views.at(slot).fields[readIndex()]; }

    // The camera pass's scene group for this view, with the field selected for this draw.
    // make builds the stock scene group around a field buffer; generation changes when the
    // stock group is made again.
    const wgpu::BindGroup& shading(unsigned slot, unsigned generation,
                                   const std::function<wgpu::BindGroup(const wgpu::Buffer&)>& make) {
        auto& view = views.at(slot);
        auto& cached = view.shading[readIndex()];
        if (!cached.group || cached.generation != generation)
            cached = {make(view.fields[readIndex()]), generation};
        return cached.group;
    }

    // Use stored camera depth or the full prepass for a fresh trace at light points. `clouds`: what they
    // leave of the sun, null for programs that do not know them.
    void encode(const wgpu::Queue& queue, const wgpu::CommandEncoder& encoder, unsigned slot,
                const wgpu::TextureView& depth, const wgpu::TextureView& motion, const gpu::detail::OcclusionFrame& frame,
                const wgpu::Buffer& trees, const wgpu::Buffer& clouds) {
        auto& view = views.at(slot);
        const auto& step = work.step;
        auto& images = view.passes[step.write];
        if (!images.group || images.depth.Get() != depth.Get() || images.motion.Get() != motion.Get() ||
            images.trees.Get() != trees.Get() || images.clouds.Get() != clouds.Get()) {
            auto uniforms = bind(0, constants);
            uniforms.offset = slot * 256;
            uniforms.size = sizeof(frame);
            const std::array entries{uniforms,
                                     bind(1, depth),
                                     bind(2, motion),
                                     bind(3, view.raw),
                                     bind(4, view.fields[step.read]),
                                     bind(5, view.fields[step.write]),
                                     bind(6, trees),
                                     bind(7, nearest),
                                     bind(8, clouds)};
            const wgpu::BindGroupDescriptor desc{.layout = layout, .entryCount = entries.size() - !clouds, .entries = entries.data()};
            auto next = gpu.CreateBindGroup(&desc);
            if (!next)
                throw std::runtime_error("WebGPU ambient occlusion binding failed");
            images = {std::move(next), depth, motion, trees, clouds};
        }
        queue.WriteBuffer(constants, slot * 256, &frame, sizeof(frame));
        const wgpu::ComputePassDescriptor label{.label = "Ambient occlusion"};
        auto pass = beginPass(encoder, label);
        pass.SetBindGroup(0, images.group);
        // Dispatches in one pass see each other's storage writes.
        work.record(horizon, traced, filter, atPoints[0], atPoints[1], atPoints[2], false,
                    [&](const wgpu::ComputePipeline& program, glm::uvec3 groups, bool, bool) {
            pass.SetPipeline(program);
            pass.DispatchWorkgroups(groups.x, groups.y, groups.z);
        });
        pass.End();
    }
    void release(unsigned slot) {
        auto& view = views.at(slot);
        for (auto* buffer : {&view.raw, &view.fields[0], &view.fields[1]})
            gpu.retire(*buffer);
        view = {};
    }
    [[nodiscard]] uint64_t bytes(unsigned slot) const { return views.at(slot).bytes; }

  private:
    struct Shading {
        wgpu::BindGroup group;
        unsigned generation = 0;
    };
    struct Images {
        wgpu::BindGroup group;
        wgpu::TextureView depth, motion;
        wgpu::Buffer trees, clouds;
    };
    struct View : gpu::passes::occlusion::Storage<wgpu::Buffer> {
        std::array<Shading, 2> shading;
        std::array<Images, 2> passes;
    };
    Device gpu;
    wgpu::BindGroupLayout layout;
    wgpu::ComputePipeline horizon, traced, filter;
    std::array<wgpu::ComputePipeline, 3> atPoints; // Rays, smoothing and the filter from light points.
    wgpu::Buffer constants, empty;
    wgpu::Sampler nearest;
    std::vector<View> views;
    SubmissionCheck allocation;
    gpu::passes::occlusion::Work work; // Of the view being recorded.
};

} // namespace engine::webgpu
