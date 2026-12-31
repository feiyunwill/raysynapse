#pragma once
// Output pass of the D3D12 Pipeline: automatic exposure and HDR encoding. The
// resolve writes exposed linear colour and its luminance into a view-sized
// RGBA16F image. This pass meters it, adapts the view's exposure on the GPU and
// maps it to the window or target. Everything here exists only with
// Quality::outputPass. Root signature, heaps and images are its own.

#include "../hud.hpp"
#include "../passes/bloom.hpp"
#include "effects.hpp"
#include "../passes/output.hpp"
#include "pipeline.hpp"
#include "timing.hpp"
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

namespace engine::gpu::d3d12 {

class OutputPass {
  public:
    static constexpr UINT SLOTS = 1 + UINT(maxTargets);
    static constexpr UINT RING = 64;    // Readback entries of 32 bytes.
    static constexpr UINT STRIDE = 256; // Bytes of state per view slot, as output.slang lays them out.

    // shared: also create the bloom pyramid (Quality::bloomPyramid) with it. program: what writes the display.
    void create(Context& context, const std::filesystem::path& directory, EffectContext* shared = nullptr, const char* program = "output-ps.dxil") {
        const D3D12_DESCRIPTOR_RANGE image{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
        const D3D12_DESCRIPTOR_RANGE glow{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, 0};
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        constants.Constants = {0, 0, UINT(sizeof(detail::OutputFrame) / 4)};
        const std::array params{constants, table(image), descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                                descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                                descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1), table(glow)};
        const std::array samplers{sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_MIRROR)};
        root = signature(*context.gpu.Get(), params, samplers);
        const Shader meterCs(directory / "output-meter.dxil"), adaptCs(directory / "output-adapt.dxil");
        D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
        compute.pRootSignature = root.Get();
        compute.CS = meterCs.code();
        meter = build(context, compute, "Create exposure meter");
        compute.CS = adaptCs.code();
        adapt = build(context, compute, "Create exposure adaptation");
        const Shader vs(directory / "output-vs.dxil"), ps(directory / program);
        auto desc = graphics(root.Get(), vs, ps.code(), true, true);
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = OUTPUT_FORMAT;
        sdr = build(context, desc);
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        if (std::string_view(program) == "output-ps.dxil") {
            const Shader adaptivePs(directory / "adaptive-ps.dxil");
            auto sparse = desc;
            sparse.PS = adaptivePs.code();
            boundedDisplay = build(context, sparse);
            const D3D12_DESCRIPTOR_RANGE inputRange{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0};
            const D3D12_DESCRIPTOR_RANGE resolved{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, 0};
            const std::array bindings{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0), table(inputRange), table(resolved),
                                      descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)};
            boundedRoot = signature(*context.gpu.Get(), bindings, samplers);
            const auto createPass = [&](const char* name) {
                const Shader shader(directory / name);
                D3D12_COMPUTE_PIPELINE_STATE_DESC step{};
                step.pRootSignature = boundedRoot.Get();
                step.CS = shader.code();
                return build(context, step, name);
            };
            scoreTiles = createPass("adaptive-scoreTiles.dxil");
            D3D12_FEATURE_DATA_D3D12_OPTIONS1 lanes{};
            const bool fixed32 = SUCCEEDED(context.gpu->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,
                                                                            &lanes, sizeof(lanes))) &&
                                 lanes.WaveOps && lanes.WaveLaneCountMin == 32 &&
                                 lanes.WaveLaneCountMax == 32;
            selectTiles = createPass(fixed32 ? "adaptive-selectWave.dxil" : "adaptive-selectTiles.dxil");
            sampleTiles = createPass("adaptive-sampleTiles.dxil");
        }
#endif
        desc.RTVFormats[0] = HDR_FORMAT;
        hdr = build(context, desc);
        const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        bins = context.buffer(detail::outputBins * 2 * 4, D3D12_RESOURCE_STATE_COMMON, D3D12_HEAP_TYPE_DEFAULT,
                              L"Exposure histogram", uav);
        states = context.buffer(SLOTS * STRIDE, D3D12_RESOURCE_STATE_COMMON, D3D12_HEAP_TYPE_DEFAULT,
                                L"Exposure states", uav);
        readback = context.buffer(RING * 32, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_HEAP_TYPE_READBACK,
                                  L"Exposure readback");
        // Linear images, then each view's bloom sum. A view without one reads a null descriptor.
        heap.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2 * SLOTS);
        device = context.gpu.Get();
        for (UINT i = 0; i < SLOTS; ++i)
            noGlow(i);
        effects = shared;
        if (effects)
            bloom.create(*effects, SLOTS);
        rtvs.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, SLOTS);
        images.resize(SLOTS);
        ring.resize(RING);
        // Zero the histogram and every state, so the first frame of each view is invalid.
        const auto allocator = context.allocator();
        const auto list = context.commandList(*allocator.Get());
        zero(*list.Get(), context);
        context.wait(context.submit(*list.Get()));
        context.diagnostics();
    }
    [[nodiscard]] bool ready() const { return root != nullptr; }

    // The resolve target for a view. Replacing an image of another size drains the GPU.
    D3D12_CPU_DESCRIPTOR_HANDLE prepare(Context& context, UINT slot, UINT width, UINT height) {
        auto& image = images.at(slot);
        if (image) {
            const auto desc = image->GetDesc();
            if (desc.Width == width && desc.Height == height)
                return rtvs.cpu(slot);
            context.drain();
            if (bloom.ready()) { // The pyramid reads the image being replaced.
                bloom.release(*effects, slot);
                noGlow(slot);
            }
        }
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        Resource scratch;
        const UINT64 count = UINT64((width + 7) / 8) * ((height + 7) / 8);
        if (acceptsTiles(width, height))
            scratch = context.buffer(4 * (count + 65 * (count / 50)), D3D12_RESOURCE_STATE_COMMON,
                                     D3D12_HEAP_TYPE_DEFAULT, L"Adaptive display tiles",
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
#endif
        D3D12_CLEAR_VALUE clear{};
        clear.Format = HDR_FORMAT;
        image = context.create(imageDesc(width, height, HDR_FORMAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                               D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_HEAP_TYPE_DEFAULT,
                               L"Linear display", &clear);
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        tileLists.at(slot) = std::move(scratch);
#endif
        context.gpu->CreateRenderTargetView(image.Get(), nullptr, rtvs.cpu(slot));
        context.gpu->CreateShaderResourceView(image.Get(), nullptr, heap.cpu(slot));
        return rtvs.cpu(slot);
    }
    // Only while no submitted list can read the image.
    void release(UINT slot) {
        images.at(slot).Reset();
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        tileLists.at(slot).Reset();
#endif
        if (bloom.ready()) {
            bloom.release(*effects, slot);
            noGlow(slot);
        }
    }
    [[nodiscard]] ID3D12Resource& image(UINT slot) const { return *images.at(slot).Get(); }
    // Bytes of the view's linear image, zero without one.
    [[nodiscard]] UINT64 imageBytes(Context& context, UINT slot) const {
        if (!images.at(slot))
            return 0;
        const auto desc = images[slot]->GetDesc();
        auto bytes = context.gpu->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        if (tileLists.at(slot)) {
            const auto tiles = tileLists.at(slot)->GetDesc();
            bytes += context.gpu->GetResourceAllocationInfo(0, 1, &tiles).SizeInBytes;
        }
#endif
        return bytes;
    }

#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
    [[nodiscard]] bool acceptsTiles(UINT width, UINT height) const {
        const UINT64 count = UINT64((width + 7) / 8) * ((height + 7) / 8);
        return boundedRoot && count >= 50 && count <= 65535;
    }

    // The camera heap is still bound. Borrow only this view's resolve inputs and output.
    // The caller consumes the list immediately in record(), on the same command list.
    bool revisit(List& list, const detail::OutputFrame& frame, D3D12_GPU_VIRTUAL_ADDRESS camera,
                 D3D12_GPU_DESCRIPTOR_HANDLE inputs, D3D12_GPU_DESCRIPTOR_HANDLE resolved,
                 const std::array<ID3D12Resource*, 4>& imagesIn) {
        auto& store = tileLists.at(frame.view.x);
        if (!store || !boundedRoot || frame.display.w <= 0 || frame.display.x > 0 || frame.exposure.y > 0 ||
            frame.view.w || frame.frame.z || frame.frame.w)
            return false;
        for (auto* image : imagesIn)
            if (!image)
                return false;
        const TimedPass pass(list, "Adaptive sampling");
        constexpr auto read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        constexpr auto both = read | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        constexpr auto writing = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        for (auto* image : imagesIn)
            transition(list, *image, read, both);
        transition(list, *store.Get(), D3D12_RESOURCE_STATE_COMMON, writing);
        list.SetComputeRootSignature(boundedRoot.Get());
        list.SetComputeRootConstantBufferView(0, camera);
        list.SetComputeRootDescriptorTable(1, inputs);
        list.SetComputeRootDescriptorTable(2, resolved);
        list.SetComputeRootUnorderedAccessView(3, store->GetGPUVirtualAddress());
        const UINT x = (frame.view.y + 7) / 8, y = (frame.view.z + 7) / 8;
        list.SetPipelineState(scoreTiles.Get());
        list.Dispatch(x, y, 1);
        uavBarrier(list, *store.Get());
        list.SetPipelineState(selectTiles.Get());
        list.Dispatch(1, 1, 1);
        uavBarrier(list, *store.Get());
        list.SetPipelineState(sampleTiles.Get());
        list.Dispatch(x * y / 50, 1, 1);
        transition(list, *store.Get(), writing, read);
        for (auto* image : imagesIn)
            transition(list, *image, both, read);
        return true;
    }

#endif
    // After the resolve: the linear image is in the render target state and the
    // output target is bound for drawing. Leaves the linear image readable.
    // generation stamps the reading so a slot given to another view drops it.
    // A frame with bloom levels (view.w) builds the pyramid first: call prepareBloom before.
    void record(List& list, const detail::OutputFrame& frame, D3D12_CPU_DESCRIPTOR_HANDLE output, bool hdrOutput,
                std::uint32_t generation, [[maybe_unused]] bool bounded = false) {
        const UINT slot = frame.view.x;
        auto& linear = *images.at(slot).Get();
        constexpr auto shaderRead =
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        transition(list, linear, D3D12_RESOURCE_STATE_RENDER_TARGET, shaderRead);
        if (frame.view.w > 0) {
            EffectContext::Recorder recorder(list, *effects);
            bloom.record(recorder, slot);
        }
        ID3D12DescriptorHeap* heaps[] = {heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        constexpr UINT words = sizeof(detail::OutputFrame) / 4;
        const bool automatic = frame.exposure.y > 0;
        auto& state = *states.Get();
        if (automatic) {
            const TimedPass pass(list, "Exposure");
            list.SetComputeRootSignature(root.Get());
            list.SetComputeRoot32BitConstants(0, words, &frame, 0);
            list.SetComputeRootDescriptorTable(1, heap.gpu(slot));
            list.SetComputeRootUnorderedAccessView(2, bins->GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, state.GetGPUVirtualAddress());
            move(list, *bins.Get(), binsState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            move(list, state, statesState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.SetPipelineState(meter.Get());
            const auto groups = passes::output::meter({frame.view.y, frame.view.z}, passes::output::MeterEdge::padded);
            list.Dispatch(groups.width, groups.height, 1);
            uavBarrier(list, *bins.Get());
            list.SetPipelineState(adapt.Get());
            list.Dispatch(1, 1, 1);
            uavBarrier(list, state);
            uavBarrier(list, *bins.Get()); // Cleared for the next view in this list.
            move(list, state, statesState, readable);
            // Keep the reading without waiting. Skip it if the ring entry is still on its way.
            auto& entry = ring[next];
            if (!entry.pending) {
                list.CopyBufferRegion(readback.Get(), next * 32, &state, slot * STRIDE, 32);
                entry = {0, slot, generation, frame.frame.x, true, true};
                next = (next + 1) % RING;
            }
        }
        move(list, state, statesState, readable);
        const TimedPass pass(list, "Output");
        list.SetGraphicsRootSignature(root.Get());
        list.SetGraphicsRoot32BitConstants(0, words, &frame, 0);
        list.SetGraphicsRootDescriptorTable(1, heap.gpu(slot));
        list.SetGraphicsRootDescriptorTable(5, heap.gpu(SLOTS + slot));
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        if (bounded) {
            list.SetGraphicsRootShaderResourceView(4, tileLists.at(slot)->GetGPUVirtualAddress());
            list.SetPipelineState(boundedDisplay.Get());
        } else
#endif
        {
            list.SetGraphicsRootShaderResourceView(4, state.GetGPUVirtualAddress());
            list.SetPipelineState(hdrOutput ? hdr.Get() : sdr.Get());
        }
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.OMSetRenderTargets(1, &output, FALSE, nullptr);
        list.DrawInstanced(3, 1, 0, 0);
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
        if (bounded)
            transition(list, *tileLists.at(slot).Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COMMON);
#endif
        transition(list, linear, shaderRead, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    // Before recording a frame with bloom levels: the pyramid's images for the view's
    // linear image, made on first use. Throws if Quality::bloomPyramid was not reserved.
    void prepareBloom(Context& context, UINT slot) {
        if (!bloom.ready())
            throw std::logic_error("The bloom pyramid was not created");
        const auto desc = images.at(slot)->GetDesc();
        const auto& sum = bloom.prepare(*effects, slot, {images[slot]}, {UINT(desc.Width), desc.Height});
        if (glows[slot].Get() == sum.resource.Get())
            return;
        glows[slot] = sum.resource;
        context.gpu->CreateShaderResourceView(sum.resource.Get(), nullptr, heap.cpu(SLOTS + slot));
    }

    // Wait until the reading of one frame of a view is on the CPU, if it was submitted and is
    // still on the GPU. The frame's own slot would be waited for before reuse in any case.
    void await(Context& context, UINT slot, std::uint64_t frame) {
        for (const auto& entry : ring)
            if (entry.pending && !entry.unsubmitted && entry.slot == slot && entry.frame == std::uint32_t(frame)) {
                context.wait(entry.serial);
                return;
            }
    }

    // Before a resolve that reads the view's state: GPU address of its 256 bytes.
    D3D12_GPU_VIRTUAL_ADDRESS stateFor(List& list, UINT slot) {
        move(list, *states.Get(), statesState, readable);
        return states->GetGPUVirtualAddress() + UINT64(slot) * STRIDE;
    }

    // The list holding the entries recorded since the last call was submitted.
    void submitted(UINT64 serial) {
        binsState = statesState = D3D12_RESOURCE_STATE_COMMON;
        for (auto& entry : ring)
            if (entry.pending && entry.unsubmitted) {
                entry.serial = serial;
                entry.unsubmitted = false;
            }
    }
    // A failed submission records nothing that will ever finish.
    void abandon() {
        binsState = statesState = D3D12_RESOURCE_STATE_COMMON;
        for (auto& entry : ring)
            if (entry.unsubmitted)
                entry = {};
    }

    // Collect finished readings. Never waits.
    template <class Read> void poll(Context& context, Read&& read) {
        bool any = false;
        for (const auto& entry : ring)
            any = any || (entry.pending && !entry.unsubmitted && context.finished(entry.serial));
        if (!any)
            return;
        const Mapping mapped(*readback.Get(), {0, RING * 32});
        for (UINT i = 0; i < RING; ++i) {
            auto& entry = ring[i];
            if (!entry.pending || entry.unsubmitted || !context.finished(entry.serial))
                continue;
            float values[8];
            std::memcpy(values, mapped.data() + i * 32, sizeof(values));
            read(entry.slot, entry.generation, detail::parseReading(values));
            entry = {};
        }
    }

  private:
    struct Entry {
        UINT64 serial = 0;
        UINT slot = 0;
        std::uint32_t generation = 0; // OutputTrack generation of the slot when recorded.
        std::uint32_t frame = 0;      // The view's frame number, low 32 bits.
        bool pending = false, unsubmitted = false;
    };
    // States of the two buffers in the list being recorded. Buffers decay to COMMON
    // when a list finishes, so every list starts from COMMON.
    D3D12_RESOURCE_STATES binsState = D3D12_RESOURCE_STATE_COMMON, statesState = D3D12_RESOURCE_STATE_COMMON;
    void move(List& list, ID3D12Resource& resource, D3D12_RESOURCE_STATES& now, D3D12_RESOURCE_STATES wanted) {
        if (now != wanted)
            transition(list, resource, now, wanted);
        now = wanted;
    }
    static constexpr auto readable = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                     D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
    ComPtr<ID3D12RootSignature> root;
    Pipeline meter, adapt, sdr, hdr;
#ifdef RAYSYNAPSE_EXPERIMENTAL_ADAPTIVE_RESOLVE
    ComPtr<ID3D12RootSignature> boundedRoot;
    Pipeline scoreTiles, selectTiles, sampleTiles, boundedDisplay;
    std::array<Resource, SLOTS> tileLists{};
#endif
    Resource bins, states, readback;
    Descriptors heap, rtvs;
    std::vector<Resource> images;
    EffectContext* effects = nullptr;
    passes::output::BloomPyramid<EffectContext> bloom;
    std::array<Resource, SLOTS> glows; // What each view's descriptor of the bloom sum names.
    std::vector<Entry> ring;
    UINT next = 0;

    ID3D12Device* device = nullptr;
    void noGlow(UINT slot) {
        glows[slot].Reset();
        D3D12_SHADER_RESOURCE_VIEW_DESC none{};
        none.Format = HDR_FORMAT;
        none.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        none.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        none.Texture2D.MipLevels = 1;
        device->CreateShaderResourceView(nullptr, &none, heap.cpu(SLOTS + slot));
    }
    static void uavBarrier(List& list, ID3D12Resource& resource) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = &resource;
        list.ResourceBarrier(1, &barrier);
    }
    void zero(List& list, Context& context) {
        const UINT64 bytes = SLOTS * STRIDE + detail::outputBins * 8;
        auto upload = context.buffer(bytes, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_HEAP_TYPE_UPLOAD,
                                     L"Exposure reset");
        {
            const Mapping mapped(*upload.Get());
            std::memset(mapped.data(), 0, size_t(bytes));
        }
        list.CopyBufferRegion(states.Get(), 0, upload.Get(), 0, SLOTS * STRIDE);
        list.CopyBufferRegion(bins.Get(), 0, upload.Get(), SLOTS * STRIDE, detail::outputBins * 8);
        staging = std::move(upload);
    }
    Resource staging;
};

} // namespace engine::gpu::d3d12
