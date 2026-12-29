#pragma once

#include "scene-pass.hpp"
#include "../../render/skinning.hpp"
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
    wgpu::Buffer source, influences, palette, profileBuffer, output;
    std::vector<wgpu::BindGroup> groups; // One for each run. They differ in the profile they read.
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
            output = directOutput;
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
        const auto bytes = size_t(job.count) * sizeof(render::Vertex);
        const auto extent = destination.GetSize();
        if (offset > extent || offset % sizeof(render::Vertex) || bytes > extent - offset)
            throw std::invalid_argument("Invalid skinning target");
        if (inScene && (destination.Get() != output.Get() || offset != setup->firstVertex() * sizeof(render::Vertex)))
            throw std::invalid_argument("Direct skinning requires the original scene tail");
        // A cut on one camera must not erase the other cameras' shared pose.
        const bool holds = job.count <= capacity;
        const auto plan = history.plan(*setup, job, reset && !(retained && shared), retained && holds, &need, holds);
        if (!plan.dispatch)
            return false;
        sync(queue, plan.current.size_bytes() * 2, plan.runs.size());
        // Still frames write only the current rows. The kernel skips prior rows.
        const auto half = plan.current.size_bytes();
        queue.WriteBuffer(palette, 0, plan.current.data(), half);
        if (!plan.prior.empty())
            queue.WriteBuffer(palette, half, plan.prior.data(), half);
        const auto motion = job.motion;
        for (size_t i = 0; i < plan.runs.size(); ++i) {
            job.motion = motion | (i < plan.kept ? 2u : 0u);
            job.first = plan.runs[i].first, job.count = plan.runs[i].count;
            std::memcpy(profiles.data() + i * profileStride, &job, sizeof(job));
        }
        queue.WriteBuffer(profileBuffer, 0, profiles.data(), plan.runs.size() * profileStride);
        auto pass = beginPass(encoder, wgpu::ComputePassDescriptor{.label = "Skinning"});
        pass.SetPipeline(pipeline);
        for (size_t i = 0; i < plan.runs.size(); ++i) {
            pass.SetBindGroup(0, groups[i]);
            pass.DispatchWorkgroups((plan.runs[i].count + 127u) / 128u, 1, 1);
        }
        pass.End();
        if (inScene)
            return true;
        constexpr uint64_t stride = sizeof(render::Vertex);
        for (const auto& run : plan.runs)
            encoder.CopyBufferToBuffer(output, run.first * stride, destination, offset + run.first * stride,
                                       run.count * stride);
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
    // Bring rest vertices, influences and palette room up to date before this frame's
    // dispatch. Queue writes land before the commands of the encoder that follows them.
    void sync(const wgpu::Queue& queue, size_t rows, size_t runs) {
        using namespace wgpu;
        const auto rest = setup->rest();
        const auto stride = setup->weightStride();
        const auto count = rest.size();
        const auto allocate = [&](BufferUsage usage, uint64_t bytes) {
            BufferDescriptor desc{.label = "Skinning", .usage = usage, .size = bytes};
            return gpu.CreateBuffer(&desc);
        };
        bool rebind = groups.empty();
        if (runs * profileStride > profiles.size()) {
            profiles.resize(std::bit_ceil(runs) * profileStride);
            gpu.replace(profileBuffer, allocate(BufferUsage::Uniform | BufferUsage::CopyDst, profiles.size()));
            rebind = true;
        }
        if (rows > paletteBytes) {
            const auto bytes = render::detail::skinCapacity(rows, paletteBytes, setup->editable(), 0,
                                                            size_t(limits.maxStorageBufferBindingSize));
            gpu.replace(palette, allocate(BufferUsage::Storage | BufferUsage::CopyDst, bytes));
            paletteBytes = bytes;
            rebind = true;
        }
        if (!synced || seen != setup->layout() || count > capacity) {
            bool whole = !synced;
            if (count > capacity) {
                const auto size = room(count);
                // Written whole from the CPU copy. A copy between buffers would run after the
                // queue writes below and put old rows over new ones.
                const auto data = BufferUsage::Storage | BufferUsage::CopyDst;
                gpu.replace(source, allocate(data, uint64_t(size) * sizeof(render::Vertex)));
                gpu.replace(influences, allocate(data, uint64_t(size) * stride));
                if (!inScene)
                    gpu.replace(output, allocate(BufferUsage::Storage | BufferUsage::CopySrc, uint64_t(size) * sizeof(render::Vertex)));
                capacity = size;
                rebind = whole = true;
            }
            std::vector<std::byte> packed;
            const auto send = [&](uint32_t first, uint32_t n) {
                if (first >= count)
                    return;
                n = uint32_t(std::min<size_t>(n, count - first));
                queue.WriteBuffer(source, uint64_t(first) * sizeof(render::Vertex), rest.data() + first,
                                  size_t(n) * sizeof(render::Vertex));
                // Queue writes survive an abandoned encoder. Fixed weights only
                // need the first upload to these buffers, even if the change
                // log expired and we must resend the entire rest stream.
                if (!whole && !setup->editable())
                    return;
                if (stride == sizeof(render::SkinInfluence) && !setup->sharedWeights()) {
                    const auto weights = setup->influences();
                    queue.WriteBuffer(influences, uint64_t(first) * stride, weights.data() + first, size_t(n) * stride);
                    return;
                }
                // WriteBuffer copies before returning. Reuse at most one MiB of
                // packing space even for a whole-tail upload or recovery.
                const auto limit = uint32_t((1u << 20) / stride);
                if (packed.empty())
                    packed.resize(std::min<size_t>(count, limit) * stride);
                while (n) {
                    const auto batch = std::min(n, limit);
                    render::detail::writeSkinWeights(packed.data(), *setup, first, batch);
                    queue.WriteBuffer(influences, uint64_t(first) * stride, packed.data(), size_t(batch) * stride);
                    first += batch;
                    n -= batch;
                }
            };
            if (whole || !setup->changes(seen, send))
                send(0, uint32_t(count));
            seen = setup->layout();
            synced = true;
        }
        if (rebind)
            groups.clear();
        while (groups.size() < runs) {
            std::array entries{bind(0, profileBuffer), bind(1, source), bind(2, influences), bind(3, palette),
                               bind(4, output)};
            entries[0].offset = groups.size() * profileStride;
            entries[0].size = sizeof(render::SkinProfile);
            if (inScene) {
                entries[4].offset = uint64_t(setup->firstVertex()) * sizeof(render::Vertex);
                entries[4].size = uint64_t(count) * sizeof(render::Vertex);
            }
            const BindGroupDescriptor bindings{.layout = pipeline.GetBindGroupLayout(0),
                                               .entryCount = entries.size(),
                                               .entries = entries.data()};
            groups.push_back(gpu.CreateBindGroup(&bindings));
        }
    }
};
} // namespace engine::webgpu
