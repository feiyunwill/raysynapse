#pragma once

#include "own.hpp"
#include "../passes/cull.hpp"
#include "scene-pass.hpp"
#include "timing.hpp"
#include <cstdio>
#include <stdexcept>

namespace engine::webgpu {
// Opt-in view culling for the stock forward pass. The WGSL vertex shader reads
// the draw ID from the instance index, so every indirect command passes it as
// firstInstance. That requires the indirect-first-instance device feature. Without
// it the pass stays on the host and culls with the same predicate before direct draws.
class CullPass {
  public:
    [[nodiscard]] static bool supported(const wgpu::Device& device) {
        return device.HasFeature(wgpu::FeatureName::IndirectFirstInstance);
    }

    // load is called only when the device can execute the GPU path.
    template <class Load>
    void enable(const Device& device, const render::Scene& scene, const wgpu::Buffer& instances,
                Load&& load) {
        using namespace wgpu;
        const auto draws = scene.draws.size();
        if (source || !draws || draws > gpu::cull::MAX_COMMANDS)
            throw std::invalid_argument("Invalid culling allocation");
        source = &scene;
        capacity = draws;
        if (!supported(device)) {
            std::fprintf(stderr, "GPU culling needs indirect-first-instance. Culling on the host.\n");
            return;
        }
        Limits limits;
        if (device.GetLimits(&limits) != Status::Success)
            throw std::runtime_error("WebGPU device limits unavailable");
        const auto storage = limits.maxStorageBufferBindingSize;
        if (draws * sizeof(gpu::cull::Bounds) > storage || draws * sizeof(gpu::cull::Command) > storage ||
            draws * sizeof(gpu::cull::Indexed) > storage ||
            gpu::cull::groups(draws) > limits.maxComputeWorkgroupsPerDimension)
            throw std::invalid_argument("Scene exceeds WebGPU culling limits");
        const auto allocate = [&](BufferUsage usage, size_t bytes, const char* label) {
            BufferDescriptor desc{.label = label, .usage = usage, .size = bytes};
            auto buffer = device.CreateBuffer(&desc);
            if (!buffer)
                throw std::runtime_error("WebGPU culling allocation failed");
            return buffer;
        };
        params =
            allocate(BufferUsage::Uniform | BufferUsage::CopyDst, sizeof(gpu::cull::Params), "Cull params");
        bounds = allocate(BufferUsage::Storage | BufferUsage::CopyDst, draws * sizeof(gpu::cull::Bounds),
                          "Cull bounds");
        list = allocate(BufferUsage::Storage | BufferUsage::CopyDst, draws * sizeof(gpu::cull::Command),
                        "Cull commands");
        args = allocate(BufferUsage::Storage | BufferUsage::Indirect, draws * sizeof(gpu::cull::Indexed),
                        "Culled draw arguments");
        room = {params.GetSize(), bounds.GetSize(), list.GetSize(), args.GetSize()};
        const wgpu::ShaderModule module = load();
        const ComputePipelineDescriptor desc{.label = "Cull",
                                             .compute = {.module = module, .entryPoint = "cullMain"}};
        pipeline = device.CreateComputePipeline(&desc);
        if (!pipeline)
            throw std::runtime_error("WebGPU culling pipeline failed");
        const std::array entries{bind(0, params), bind(1, instances), bind(2, bounds), bind(3, list),
                                 bind(4, args)};
        const BindGroupDescriptor group{.layout = pipeline.GetBindGroupLayout(0),
                                        .entryCount = entries.size(),
                                        .entries = entries.data()};
        resources = device.CreateBindGroup(&group);
    }

    // True once Config::gpuCulling was requested, even on the host fallback.
    [[nodiscard]] bool enabled() const { return source != nullptr; }
    [[nodiscard]] bool onGpu() const { return static_cast<bool>(pipeline); }
    [[nodiscard]] const wgpu::Buffer& argumentBuffer() const { return args; }
    [[nodiscard]] size_t commandCount() const { return selection.plan.commands.size(); }

    // Host only. Call before acquiring the canvas. Returns false when this frame
    // must use survivors() and direct draws instead.
    bool prepare(std::span<const render::Draw> draws, std::span<const unsigned> ids, bool instanceRuns,
                 uint32_t firstSkinned) {
        if (!enabled())
            throw std::logic_error("Enable Config::gpuCulling for gpuDriven frames");
        return selection.prepare(source->draws, draws, ids, firstSkinned, capacity, instanceRuns, onGpu(), [] {
            std::fprintf(stderr, "GPU culling capacity exceeded. Culling this frame on the host.\n");
        });
    }

    std::span<const unsigned> survivors(const glm::mat4& viewProjection,
                                        std::span<const render::Instance> instances,
                                        std::span<const unsigned> ids) {
        return selection.survivors(viewProjection, instances, ids);
    }

    // Queue writes precede this submission and follow every earlier one.
    void encode(const wgpu::Queue& queue, const wgpu::CommandEncoder& encoder,
                const glm::mat4& viewProjection, size_t instanceCount) {
        if (!onGpu())
            throw std::logic_error("GPU culling unavailable");
        const auto work = selection.dispatch(viewProjection, gpu::cull::FIRST_INSTANCE_ID, instanceCount, room);
        if (revision != selection.revision) {
            queue.WriteBuffer(bounds, 0, selection.table.data(), work.boundsBytes);
            revision = selection.revision;
        }
        if (!work.groups)
            return;
        queue.WriteBuffer(params, 0, &work.params, sizeof(work.params));
        queue.WriteBuffer(list, 0, selection.plan.commands.data(), work.commandBytes);
        const wgpu::ComputePassDescriptor label{.label = "Cull"};
        auto pass = beginPass(encoder, label);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, resources);
        pass.DispatchWorkgroups(work.groups, 1, 1);
        pass.End();
    }

    [[nodiscard]] const gpu::cull::Plan& selected() const noexcept { return selection.plan; }

  private:
    wgpu::ComputePipeline pipeline;
    wgpu::Buffer params, bounds, list, args;
    wgpu::BindGroup resources;
    const render::Scene* source = nullptr;
    gpu::passes::Cull selection;
    gpu::passes::Cull::Buffers room{};
    std::uint64_t revision = 0;
    size_t capacity = 0;
};
} // namespace engine::webgpu
