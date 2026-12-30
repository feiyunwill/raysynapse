#pragma once

#include "scene-pass.hpp"
#include "../passes/deform.hpp"
#include "skin-storage.hpp"
#include "submission-check.hpp"
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::webgpu {
// Opt-in linear blend skinning of the whole deformation tail. Rest vertices and influences
// are written on the first frame and again where a setup that takes actors later changed.
// Storage doubles when the tail outgrows it. Each frame writes only palette rows and a
// profile for every run of shown actors; queue ordering covers buffers read by earlier
// submissions.
class SkinPass {
    wgpu::ComputePipeline pipeline;
    using Storage = SkinStorage<wgpu::Buffer, wgpu::BindGroup>;
    Storage storage;
    SubmissionCheck allocation;
    std::vector<std::byte> profiles;
    size_t profileStride{};
    const render::Skinning* setup{};
    render::SkinHistory history;

  public:
    [[nodiscard]] bool active() const { return setup != nullptr; }
    [[nodiscard]] bool direct() const noexcept { return inScene; }
    // Empty when disabled and while a setup holds no vertices. Validates the frame before
    // any command is recorded.
    [[nodiscard]] render::SkinProfile profile(bool packedMotion, unsigned firstPackedDraw) const {
        allocation.check("Unconfirmed WebGPU skinning allocation. Recreate the pipeline");
        return setup && setup->vertices() ? setup->profile(packedMotion, firstPackedDraw) : render::SkinProfile{};
    }

    void create(const Device& device, const wgpu::Queue&, const wgpu::ShaderModule& module,
                const render::Skinning& skinning, const render::Scene& scene, bool retainPositions,
                const wgpu::Buffer& directOutput) {
        using namespace wgpu;
        skinning.associate(scene);
        if (setup || device.GetLimits(&limits) != Status::Success || limits.maxStorageBuffersPerShaderStage < 4 ||
            (!skinning.editable() && (skinning.rest().empty() || !skinning.joints())))
            throw std::invalid_argument("Invalid skinning allocation");
        fits(skinning);
        gpu = device;
        profileStride = std::max<size_t>(sizeof(render::SkinProfile), limits.minUniformBufferOffsetAlignment);
        const ComputePipelineDescriptor desc{.compute = {.module = module, .entryPoint = "skinVertices"}};
        pipeline = device.CreateComputePipeline(&desc);
        history = {};
        synced = false;
        setup = &skinning;
        retained = retainPositions;
        // A fixed tail never moves or grows. ScenePass owns this buffer. Never
        // retire it through the skinning scratch allocator.
        if (directOutput) {
            storage.current.output = directOutput;
            inScene = true;
        }
    }

    // The scene was edited: its vertex buffer may be new and the tail may have moved. Call
    // follows() before the edit, which throws std::length_error when the setup has outgrown
    // what this device binds, and edited() after it.
    void follows(const render::Scene& scene) const {
        if (!setup)
            return;
        setup->associate(scene);
        fits(*setup);
    }
    void edited() { history.invalidate(); }
    // Bytes the device holds for rest vertices, influences and results once the next frame
    // has made room for the setup.
    [[nodiscard]] uint64_t reserved() const {
        return setup ? uint64_t(room(setup->vertices())) * ((inScene ? 1 : 2) * sizeof(render::Vertex) + setup->weightStride())
                     : 0;
    }

    // Records the dispatches and any copy into the vertex stream before scene
    // passes and returns true. An unchanged still pose records nothing and
    // keeps the last submitted result. Vertices outside `need` keep an old pose.
    bool encode(const wgpu::Queue& queue, const wgpu::CommandEncoder& encoder,
                const wgpu::Buffer& destination, size_t offset, render::SkinProfile job, bool reset, bool shared,
                const render::SkinNeed& need) {
        if (!setup)
            throw std::invalid_argument("Invalid skinning frame");
        const auto extent = destination.GetSize();
        if (inScene && (destination.Get() != storage.current.output.Get() || offset != setup->firstVertex() * sizeof(render::Vertex)))
            throw std::invalid_argument("Direct skinning requires the original scene tail");
        namespace df = gpu::passes::deform;
        const df::Pose work(*setup, history, job, need, reset, shared, retained, job.count <= capacity, offset, extent);
        const auto& plan = work.plan;
        if (!plan.dispatch)
            return false;
        sync(queue, work);
        const auto& held = storage.current;
        // Still frames write only the current rows. The kernel skips prior rows.
        const auto half = plan.current.size_bytes();
        queue.WriteBuffer(held.palette, 0, plan.current.data(), half);
        if (!plan.prior.empty())
            queue.WriteBuffer(held.palette, half, plan.prior.data(), half);
        size_t used = 0;
        work.each(df::Rows::expanded, [&](const df::Dispatch& call) {
            std::memcpy(profiles.data() + used, &call.profile, sizeof(call.profile));
            used += profileStride;
        });
        queue.WriteBuffer(held.profile, 0, profiles.data(), used);
        auto pass = beginPass(encoder, wgpu::ComputePassDescriptor{.label = "Skinning"});
        pass.SetPipeline(pipeline);
        size_t i = 0;
        work.each(df::Rows::expanded, [&](const df::Dispatch& call) {
            pass.SetBindGroup(0, storage.groups[i++]);
            pass.DispatchWorkgroups(call.groups, 1, 1);
        });
        pass.End();
        if (inScene)
            return true;
        work.copies([&](gpu::rhi::CopyRegion copy) {
            encoder.CopyBufferToBuffer(held.output, copy.source, destination, copy.destination, copy.bytes);
        });
        return true;
    }
    // Call beside SkinUpload::committed() after a successful submission.
    void committed() { history.committed(); }

  private:
    Device gpu;
    wgpu::Limits limits;
    size_t capacity{}, paletteBytes{}; // Vertices the buffers hold.
    uint64_t seen{};
    bool synced{}, retained{}, inScene{};

    [[nodiscard]] size_t room(size_t count) const {
        // Report the same spare room before the first pose that sync() can
        // actually bind, including on devices with a non-power-of-two limit.
        const auto most = size_t(limits.maxStorageBufferBindingSize / std::max(sizeof(render::Vertex), setup->weightStride()));
        return render::detail::skinCapacity(count, capacity, setup->editable(), 1024,
                                            std::min(most, render::Skinning::MAX_VERTICES));
    }
    void fits(const render::Skinning& skinning) const {
        const uint64_t binding = limits.maxStorageBufferBindingSize;
        if (uint64_t(skinning.vertices()) * std::max(sizeof(render::Vertex), skinning.weightStride()) > binding ||
            uint64_t(skinning.joints()) * 2 * render::Skinning::JOINT_FLOATS * sizeof(float) > binding ||
            skinning.vertices() > size_t(limits.maxComputeWorkgroupsPerDimension) * 128)
            throw std::length_error("GPU skinning has outgrown what this device binds: " +
                                    std::to_string(skinning.vertices()) + " vertices and " +
                                    std::to_string(skinning.joints()) + " joints");
    }
    // Build the full set before publishing any replacement. A late browser
    // refusal is different from a synchronous allocation or binding failure.
    void reserve(const gpu::passes::deform::Pose& work, size_t count) {
        using namespace wgpu;
        const auto runs = work.plan.runs.size();
        const auto rows = work.plan.current.size_bytes() * 2;
        const auto limit = size_t(std::min<uint64_t>(SIZE_MAX, limits.maxBufferSize) / profileStride);
        if (runs > limit)
            throw std::length_error("Too many visible skinning runs");
        const auto profileBytes = runs * profileStride;
        const bool rebind = profileBytes > profiles.size() || rows > paletteBytes || count > capacity;
        if (!rebind && runs <= storage.groups.size())
            return;
        std::vector<std::byte> profilesNext;
        if (profileBytes > profiles.size())
            profilesNext.resize(std::min(std::bit_ceil(runs), limit) * profileStride);
        const auto nextCapacity = room(count);
        const auto nextPalette = render::detail::skinCapacity(rows, paletteBytes, setup->editable(), 0,
            size_t(std::min<uint64_t>(SIZE_MAX, limits.maxStorageBufferBindingSize)));
        const auto allocate = [&](BufferUsage usage, uint64_t bytes) {
            BufferDescriptor desc{.label = "Skinning", .usage = usage, .size = bytes};
            auto buffer = gpu.CreateBuffer(&desc);
            if (!buffer || buffer.GetSize() < bytes)
                throw std::runtime_error("WebGPU skinning allocation failed");
            return buffer;
        };
        const auto make = [&](Storage::Set& next) {
            const auto data = BufferUsage::Storage | BufferUsage::CopyDst;
            if (!profilesNext.empty())
                next.profile = allocate(BufferUsage::Uniform | BufferUsage::CopyDst, profilesNext.size());
            if (nextPalette > paletteBytes)
                next.palette = allocate(data, nextPalette);
            if (count > capacity) {
                const auto bytes = uint64_t(nextCapacity) * sizeof(render::Vertex);
                next.source = allocate(data, bytes);
                next.influences = allocate(data, uint64_t(nextCapacity) * setup->weightStride());
                if (!inScene)
                    next.output = allocate(BufferUsage::Storage | BufferUsage::CopySrc, bytes);
            }
            work.check(gpu::passes::deform::Rows::expanded, {next.source.GetSize(), next.influences.GetSize(),
                next.palette.GetSize(), inScene ? count * sizeof(render::Vertex) : next.output.GetSize()});
        };
        const auto group = [&](const Storage::Set& next, size_t i) {
            std::array entries{bind(0, next.profile), bind(1, next.source), bind(2, next.influences),
                               bind(3, next.palette), bind(4, next.output)};
            entries[0].offset = i * profileStride;
            entries[0].size = sizeof(render::SkinProfile);
            if (inScene) {
                entries[4].offset = uint64_t(setup->firstVertex()) * sizeof(render::Vertex);
                entries[4].size = uint64_t(count) * sizeof(render::Vertex);
            }
            const BindGroupDescriptor bindings{.layout = pipeline.GetBindGroupLayout(0),
                                               .entryCount = entries.size(),
                                               .entries = entries.data()};
            return gpu.CreateBindGroup(&bindings);
        };
        allocation.observe(gpu, [&] {
            storage.replace(runs, rebind, make, group, [&](const Buffer& old) { gpu.retire(old); });
        });
        if (!profilesNext.empty())
            profiles.swap(profilesNext);
        paletteBytes = nextPalette;
        if (count > capacity)
            synced = false;
        capacity = nextCapacity;
    }

    // Queue writes survive an abandoned encoder. Fixed weights only need the
    // first upload to these buffers, even when the change log expires.
    void sync(const wgpu::Queue& queue, const gpu::passes::deform::Pose& work) {
        const auto rest = setup->rest();
        const auto count = rest.size();
        const auto stride = setup->weightStride();
        const bool whole = !synced || count > capacity;
        const bool edited = whole || seen != setup->layout();
        const bool flat = stride == sizeof(render::SkinInfluence) && !setup->sharedWeights();
        const auto limit = uint32_t((1u << 20) / stride);
        std::vector<std::byte> packed;
        if (edited && (whole || setup->editable()) && !flat)
            packed.resize(std::min<size_t>(count, limit) * stride);
        reserve(work, count);
        if (!edited)
            return;
        const auto& held = storage.current;
        const auto send = [&](uint32_t first, uint32_t n) {
            if (first >= count)
                return;
            n = uint32_t(std::min<size_t>(n, count - first));
            queue.WriteBuffer(held.source, uint64_t(first) * sizeof(render::Vertex), rest.data() + first,
                              size_t(n) * sizeof(render::Vertex));
            if (!whole && !setup->editable())
                return;
            if (flat) {
                queue.WriteBuffer(held.influences, uint64_t(first) * stride,
                                  setup->influences().data() + first, size_t(n) * stride);
                return;
            }
            while (n) {
                const auto batch = std::min(n, limit);
                render::detail::writeSkinWeights(packed.data(), *setup, first, batch);
                queue.WriteBuffer(held.influences, uint64_t(first) * stride, packed.data(), size_t(batch) * stride);
                first += batch;
                n -= batch;
            }
        };
        if (whole || !setup->changes(seen, send))
            send(0, uint32_t(count));
        seen = setup->layout();
        synced = true;
    }
};
} // namespace engine::webgpu
