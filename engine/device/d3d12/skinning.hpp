#pragma once

#include "pipeline.hpp"
#include "slot.hpp"
#include "../../render/skinning.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace engine::gpu::d3d12 {
struct SkinStorage {
    Resource source, influences, scratch;
    static constexpr size_t limit = 32u << 20;
    // Keep the exact-size allocation threshold independent of weight format.
    // Otherwise a compact setup just above it would round up to twice its size.
    static constexpr size_t threshold = limit / (sizeof(render::Vertex) + sizeof(render::SkinInfluence));

    // A fixed cast only uploads the original rows. Repeated actors select
    // them by rebasing their root views. Editable casts keep room for growth.
    static size_t restCapacity(const render::Skinning& setup, size_t count) {
        return setup.editable() ? count : setup.restRows();
    }

    static size_t weightCapacity(const render::Skinning& setup, size_t count) {
        return setup.editable() ? count : setup.weightRows();
    }

    static SkinStorage allocate(auto& context, size_t count, const render::Skinning& setup) {
        return {
            context.buffer(restCapacity(setup, count) * sizeof(render::Vertex), D3D12_RESOURCE_STATE_COMMON,
                           D3D12_HEAP_TYPE_DEFAULT, L"Skin rest vertices"),
            context.buffer(weightCapacity(setup, count) * setup.weightStride(), D3D12_RESOURCE_STATE_COMMON,
                           D3D12_HEAP_TYPE_DEFAULT, L"Skin influences"),
            setup.output() == render::Skinning::Output::scene
                ? Resource{}
                : context.buffer(count * sizeof(render::Vertex), D3D12_RESOURCE_STATE_COMMON,
                                 D3D12_HEAP_TYPE_DEFAULT, L"Skin result", D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        };
    }

    // Only during pipeline construction, before any frame starts. Keep the new
    // resources local until every copy has completed, including the last one.
    // The test context can refuse staging and stop between batches. No fault
    // switches or additional virtual calls in the player.
    static SkinStorage initial(auto& context, const render::Skinning& setup) {
        if (setup.editable() || setup.vertices() <= threshold)
            return {};
        const auto rest = setup.rest();
        if (rest.size() != setup.vertices() || rest.size() > render::Skinning::MAX_VERTICES)
            throw std::invalid_argument("Invalid initial skinning payload");
        context.wait(0);
        auto data = allocate(context, rest.size(), setup);
        // Include the extra reach of the software adapter in the staging limit.
        const auto stride = sizeof(render::Vertex) + setup.weightStride();
        const size_t batch = std::min<size_t>(setup.restRows(), (limit - context.reach(D3D12_HEAP_TYPE_UPLOAD)) / stride);
        const auto staging = context.buffer(batch * stride, D3D12_RESOURCE_STATE_GENERIC_READ,
                                            D3D12_HEAP_TYPE_UPLOAD, L"Skin payload staging");
        const auto allocator = context.allocator();
        const auto list = context.commandList(*allocator.Get());
        for (size_t first = 0; first < setup.restRows(); first += batch) {
            if (first) {
                check(allocator->Reset(), "Reset initial skinning allocator");
                check(list->Reset(allocator.Get(), nullptr), "Reset initial skinning commands");
            }
            const auto count = std::min(batch, setup.restRows() - first);
            const auto bytes = count * sizeof(render::Vertex);
            const auto weights = first < setup.weightRows() ? std::min(count, setup.weightRows() - first) : 0;
            {
                const Mapping mapped(*staging.Get());
                render::detail::writeStoredSkinRest(mapped.data(), setup, first, count);
                if (weights)
                    render::detail::writeStoredSkinWeights(mapped.data() + bytes, setup, first, weights);
            }
            // Both buffers decay to COMMON between submissions. The next copy
            // or the first dispatch promotes them for the access it needs.
            list->CopyBufferRegion(data.source.Get(), first * sizeof(render::Vertex),
                                   staging.Get(), 0, bytes);
            if (weights)
                list->CopyBufferRegion(data.influences.Get(), first * setup.weightStride(),
                                       staging.Get(), bytes, weights * setup.weightStride());
            context.wait(context.submit(*list.Get()));
        }
        context.diagnostics();
        return data;
    }
};

// Only submitted copies change what the buffers contain. If a frame is abandoned,
// ask for changes since the same layout again. Visibility and restarts can advance
// that layout without changing a single vertex.
struct SkinUpdates {
    struct Version {
        std::uint64_t layout;
        size_t count;
    };
    std::optional<Version> submitted, pending;
    std::vector<render::SkinRun> pieces;

    void begin() { pending.reset(); }
    // A fixed setup can reshape every rest vertex without changing a single
    // weight. Only a submitted copy into the current buffers survives a retry.
    [[nodiscard]] bool needsWeights(const render::Skinning& setup, size_t capacity) const {
        return setup.editable() || !submitted || setup.vertices() > capacity;
    }
    // Returns true for a full upload. Otherwise keep the unchanged part of submitted.
    bool plan(const render::Skinning& setup) {
        const auto count = setup.vertices();
        pending = Version{setup.layout(), count};
        pieces.clear();
        if (submitted && setup.changes(submitted->layout, [&](std::uint32_t first, std::uint32_t n) {
                if (first < count)
                    pieces.push_back({first, std::uint32_t(std::min<size_t>(n, count - first))});
            })) {
            // Edits can overlap across abandoned frames. Stage the final bytes only once.
            render::SkinNeed::join(pieces);
            return false;
        }
        pieces.assign(1, {0, std::uint32_t(count)});
        return true;
    }
    void committed() {
        if (pending)
            submitted = std::exchange(pending, std::nullopt);
    }
};

// Opt-in linear blend skinning of the whole deformation tail. Rest vertices and influences
// are uploaded at creation for large fixed setups and on the first frame otherwise.
// Storage doubles when the tail outgrows it. Each frame writes only the palette rows into
// the upload buffer of the current fenced frame slot.
class SkinPass {
  public:
    [[nodiscard]] bool active() const { return setup != nullptr; }
    [[nodiscard]] bool direct() const noexcept {
        return setup && setup->output() == render::Skinning::Output::scene;
    }
    // Empty when disabled and while a setup holds no vertices. Validates the frame before
    // any command is recorded.
    [[nodiscard]] render::SkinProfile profile(bool packedMotion, unsigned firstPackedDraw) {
        updates.begin(); // Also discard abandoned copies when this view needs no encode().
        return setup && setup->vertices() ? setup->profile(packedMotion, firstPackedDraw) : render::SkinProfile{};
    }

    void create(Context& context, const std::filesystem::path& shaderDirectory,
                const render::Skinning& skinning, const render::Scene& scene, bool retainPositions) {
        if (setup)
            throw std::invalid_argument("Invalid skinning allocation");
        skinning.associate(scene);
        if (!skinning.editable() && (skinning.rest().empty() || !skinning.joints()))
            throw std::invalid_argument("Invalid skinning allocation");
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        constants.Constants = {0, 0, sizeof(render::SkinProfile) / 4};
        const std::array parameters{constants, descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                                    descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                                    descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
                                    descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)};
        root = signature(*context.gpu.Get(), parameters, {});
        const auto stride = skinning.weightStride();
        const auto load = [&](const char* full, const char* four, const char* pairs, Pipeline& program) {
            const auto* name = stride == 32 ? four : stride == 48 ? pairs : full;
            Shader shader(shaderDirectory / name);
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
            desc.pRootSignature = root.Get();
            desc.CS = shader.code();
            check(context.gpu->CreateComputePipelineState(&desc, IID_PPV_ARGS(&program)), "Create skinning pipeline");
        };
        // The second program rounds a pose differently, so bodies that keep their shape stay with the first.
        load("skin-posed.dxil", "skin-four-posed.dxil", "skin-pairs-posed.dxil", posed);
        if (retainPositions)
            pipeline = posed;
        else
            load("skin.dxil", "skin-four.dxil", "skin-pairs.dxil", pipeline);
        auto initial = SkinStorage::initial(context, skinning);
        history = {};
        if (initial.source) {
            source = std::move(initial.source);
            influences = std::move(initial.influences);
            scratch = std::move(initial.scratch);
            capacity = skinning.vertices();
            updates.submitted = SkinUpdates::Version{skinning.layout(), capacity};
        }
        setup = &skinning;
        retained = retainPositions;
    }

    // The scene was edited: its vertex buffer may be new and the tail may have moved.
    // Call follows() before the edit and edited() after it.
    void follows(const render::Scene& scene) const {
        if (setup)
            setup->associate(scene);
    }
    void edited() { history.invalidate(); }
    // Bytes the device holds for rest vertices, influences and results once the next frame
    // has made room for the setup.
    [[nodiscard]] UINT64 reserved() const {
        if (!setup)
            return 0;
        const auto count = room(setup->vertices());
        const auto vertices = SkinStorage::restCapacity(*setup, count) + (direct() ? 0 : count);
        return UINT64(vertices) * sizeof(render::Vertex) +
               UINT64(SkinStorage::weightCapacity(*setup, count)) * setup->weightStride();
    }

    // Call after the fence wait of the slot that submits `list` (Slot::begin), with that
    // slot's posing storage. Returns whether the vertex stream was written. An
    // unchanged still pose keeps the last submitted result. On true the caller owns the
    // final UAV (direct) or COPY_DEST to readable-state barrier and BLAS refits. Several views of one
    // frame share the result: encode for the first of them only. Vertices outside `need`
    // keep an old pose.
    [[nodiscard]] bool encode(Context& context, List& list, Slot::Posing& frame, ID3D12Resource& destination,
                              UINT64 offset, render::SkinProfile job, bool reset, bool shared,
                              const render::SkinNeed& need) {
        if (!setup)
            throw std::invalid_argument("Invalid skinning frame");
        const auto bytes = UINT64(job.count) * sizeof(render::Vertex);
        const auto desc = destination.GetDesc();
        const auto extent = desc.Width;
        if (offset > extent || offset % sizeof(render::Vertex) || bytes > extent - offset)
            throw std::invalid_argument("Invalid skinning target");
        static_assert(sizeof(render::Vertex) % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT == 0);
        if (direct() && (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
                         offset != UINT64(setup->firstVertex()) * sizeof(render::Vertex) ||
                         (destination.GetGPUVirtualAddress() + offset) % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT))
            throw std::invalid_argument("Direct skinning requires a writable, aligned scene tail");
        // The slot's last submission has completed, so nothing still reads these.
        frame.retired.clear();
        frame.staging.Reset();
        // A cut on one camera must not erase the other cameras' shared pose.
        const bool holds = job.count <= capacity;
        const auto plan = history.plan(*setup, job, reset && !(retained && shared), retained && holds, &need, holds);
        if (!plan.dispatch)
            return false;
        const auto rows = plan.current.size_bytes() * 2;
        if (!frame.palette || frame.palette->GetDesc().Width < rows)
            frame.palette = context.buffer(setup->editable() ? std::bit_ceil(rows) : rows, D3D12_RESOURCE_STATE_GENERIC_READ,
                                           D3D12_HEAP_TYPE_UPLOAD, L"Skin palette");
        sync(context, list, frame);
        auto& palette = *frame.palette.Get();
        {
            // Still frames upload only the current rows. The kernel skips prior rows.
            const Mapping mapped(palette);
            std::memcpy(mapped.data(), plan.current.data(), plan.current.size_bytes());
            if (!plan.prior.empty())
                std::memcpy(mapped.data() + plan.current.size_bytes(), plan.prior.data(),
                            plan.prior.size_bytes());
        }
        list.SetComputeRootSignature(root.Get());
        list.SetPipelineState((plan.kept ? posed : pipeline).Get());
        const bool sharedWeights = !setup->editable() && setup->weightRows() < job.count;
        const auto rest = source->GetGPUVirtualAddress(), weights = influences->GetGPUVirtualAddress();
        const auto joints = palette.GetGPUVirtualAddress();
        const auto result = direct() ? destination.GetGPUVirtualAddress() + offset : scratch->GetGPUVirtualAddress();
        // Both targets decay to COMMON between submissions. Prefix edits also
        // return to COMMON. The first dispatch promotes the buffer to UAV.
        constexpr auto vertexSize = sizeof(render::Vertex);
        constexpr auto jointSize = render::Skinning::JOINT_FLOATS * sizeof(float);
        static_assert(jointSize % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT == 0);
        const bool sharedRest = setup->restRows() < job.count;
        const auto bind = [&](UINT64 first, UINT64 stored, UINT64 shift) {
            list.SetComputeRootShaderResourceView(1, rest + (sharedRest ? stored : first) * vertexSize);
            list.SetComputeRootShaderResourceView(2, weights + stored * setup->weightStride());
            list.SetComputeRootShaderResourceView(3, joints + shift * jointSize);
            list.SetComputeRootUnorderedAccessView(4, result + first * vertexSize);
        };
        if (!sharedWeights)
            bind(0, 0, 0);
        const auto motion = job.motion;
        for (std::size_t i = 0; i < plan.runs.size(); ++i) {
            const auto& run = plan.runs[i];
            if (i && i == plan.kept && pipeline != posed)
                list.SetPipelineState(pipeline.Get());
            job.motion = motion | (i < plan.kept ? 2u : 0u);
            const auto dispatch = [&](render::SkinRun slice) {
                job.first = slice.first, job.count = slice.count;
                list.SetComputeRoot32BitConstants(0, sizeof(job) / 4, &job, 0);
                list.Dispatch((slice.count + 127u) / 128u, 1, 1);
            };
            if (!sharedWeights) {
                dispatch(run);
                continue;
            }
            // Indices already include the first owner's palette base. Moving
            // the palette view by the difference selects this actor in both
            // current and prior rows, even for a run clipped inside an actor.
            render::detail::visitSkinBlocks(*setup, run, [&](render::SkinRun piece, UINT stored, UINT shift) {
                bind(piece.first, stored, shift);
                dispatch({0, piece.count});
            });
        }
        if (direct())
            return true;
        transition(list, *scratch.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        constexpr auto stride = UINT64(sizeof(render::Vertex));
        for (const auto& run : plan.runs)
            list.CopyBufferRegion(&destination, offset + run.first * stride, scratch.Get(), run.first * stride,
                                  run.count * stride);
        return true;
    }
    // Call beside SkinUpload::committed() after a successful submission.
    void committed() {
        history.committed();
        updates.committed();
    }

  private:
    using Frame = Slot::Posing;
    const render::Skinning* setup{};
    render::SkinHistory history;
    Resource source, influences, scratch;
    SkinUpdates updates;
    size_t capacity{};
    bool retained{};
    Pipeline pipeline, posed; // The second one can read the last position from the output.
    ComPtr<ID3D12RootSignature> root;

    [[nodiscard]] size_t room(size_t count) const {
        return render::detail::skinCapacity(count, capacity, setup->editable(), 1024, render::Skinning::MAX_VERTICES);
    }
    // Bring rest vertices and influences up to date inside this frame's commands. Buffers
    // idle in COMMON between submissions, so the copies below promote them.
    void sync(Context& context, List& list, Frame& frame) {
        const auto rest = setup->rest();
        const auto count = rest.size();
        if (updates.submitted && updates.submitted->layout == setup->layout() && count <= capacity)
            return;
        const bool whole = updates.plan(*setup);
        const auto& pieces = updates.pieces;
        size_t total = 0;
        for (const auto& piece : pieces)
            total += piece.count;
        const auto vertexBytes = sizeof(render::Vertex), weightBytes = setup->weightStride();
        const bool sendWeights = updates.needsWeights(*setup, capacity);
        // Fixed weights are sent once, on a complete first upload or its retry.
        const auto weightRows = !sendWeights ? 0 : setup->editable() ? total : setup->weightRows();
        // An immutable shared rest has only a complete first upload or its
        // retry. Mutable casts still send their individual reshaped ranges.
        const bool sharedRest = setup->restRows() < count;
        const auto restRows = sharedRest ? setup->restRows() : total;
        Resource staging;
        SkinStorage next;
        size_t nextCapacity = capacity;
        // Allocate everything before recording, so a failure leaves this pass as it was.
        if (total)
            staging = context.buffer(restRows * vertexBytes + weightRows * weightBytes, D3D12_RESOURCE_STATE_GENERIC_READ,
                                     D3D12_HEAP_TYPE_UPLOAD, L"Skin payload staging");
        if (count > capacity) {
            nextCapacity = room(count);
            next = SkinStorage::allocate(context, nextCapacity, *setup);
            frame.retired.reserve(frame.retired.size() + 3);
        }
        bool written = total != 0;
        if (next.source) {
            const auto kept = whole ? 0 : std::min(updates.submitted->count, count);
            if (kept) {
                list.CopyBufferRegion(next.source.Get(), 0, source.Get(), 0, kept * vertexBytes);
                list.CopyBufferRegion(next.influences.Get(), 0, influences.Get(), 0, kept * weightBytes);
                written = true;
            }
            for (auto* old : {std::addressof(source), std::addressof(influences), std::addressof(scratch)})
                if (*old)
                    frame.retired.push_back(std::move(*old));
            source = std::move(next.source);
            influences = std::move(next.influences);
            scratch = std::move(next.scratch);
            capacity = nextCapacity;
            updates.submitted.reset(); // The new buffers need a full upload if this list is abandoned.
        }
        if (total) {
            const Mapping mapped(*staging.Get());
            size_t at = 0;
            for (const auto& piece : pieces) {
                const auto rows = sharedRest ? restRows : piece.count;
                render::detail::writeStoredSkinRest(mapped.data() + at, *setup, piece.first, rows);
                list.CopyBufferRegion(source.Get(), piece.first * vertexBytes, staging.Get(), at, rows * vertexBytes);
                at += rows * vertexBytes;
                if (!sendWeights)
                    continue;
                const auto n = setup->editable() ? piece.count : weightRows;
                render::detail::writeStoredSkinWeights(mapped.data() + at, *setup, piece.first, n);
                list.CopyBufferRegion(influences.Get(), piece.first * weightBytes, staging.Get(), at, n * weightBytes);
                at += n * weightBytes;
            }
            frame.staging = std::move(staging);
        }
        if (written) {
            transition(list, *source.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (sendWeights)
                transition(list, *influences.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
    }
};
} // namespace engine::gpu::d3d12
