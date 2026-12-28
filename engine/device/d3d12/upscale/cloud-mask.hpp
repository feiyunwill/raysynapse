#pragma once

#include "../upscale-part.hpp"
#include "../pipeline.hpp"
#include "../timing.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace engine::gpu::d3d12 {

// Shared high-cloud drift comparison programs for both the built-in FSR bridge
// and AMD's signed runtime bridge. DLSS uses no masks and leaves this unused.
struct CloudMaskPrograms {
    ComPtr<ID3D12RootSignature> pictureRoot, maskRoot;
    Pipeline pictureProgram, maskProgram;

    void create(Context& gpu, const std::filesystem::path& directory,
                const D3D12_GRAPHICS_PIPELINE_STATE_DESC& maskTemplate) {
        const auto shader = [&](const char* name) {
            auto file = directory / name;
            if (!std::filesystem::is_regular_file(file))
                throw std::runtime_error(std::string("Upscale program missing: ") + name);
            return Shader(file);
        };
        const auto smoothSampler = sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        const auto wrapSampler = sampler(1, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP);
        const D3D12_DESCRIPTOR_RANGE maskSources{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0};
        maskRoot = signature(*gpu.gpu.Get(),
            std::array{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
                       descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 1), table(maskSources)},
            std::array{smoothSampler});
        const auto cloudMask = shader("upscale-cloud-mask.dxil");
        auto cloudDraw = maskTemplate; // The same R8G8 mask target and MAX blending.
        cloudDraw.pRootSignature = maskRoot.Get();
        cloudDraw.PS = cloudMask.code();
        maskProgram = build(gpu, cloudDraw);

        const D3D12_DESCRIPTOR_RANGE pictureSources{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 0, 0, 0};
        const D3D12_DESCRIPTOR_RANGE destination{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
        pictureRoot = signature(*gpu.gpu.Get(),
            std::array{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
                       descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 1),
                       table(pictureSources), table(destination)},
            std::array{smoothSampler, wrapSampler});
        const auto cloudPicture = shader("upscale-cloud-picture.dxil");
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = pictureRoot.Get();
        desc.CS = cloudPicture.code();
        pictureProgram = build(gpu, desc, "Create upscale preceding cloud drift");
    }
};

// Per-view cloud drift state, flight upload buffer and descriptor slots shared
// between the built-in FSR bridge and AMD's signed runtime bridge.
class CloudMask {
  public:
    static constexpr UINT STRIDE = 512, SLOTS = 9;
    static_assert(STRIDE >= sizeof(upscaling::CloudConstants) && STRIDE % 256 == 0);

    enum class AllocResult { ok, overBudget, refused };
    struct Storage {
        Resource upload;
        std::array<std::array<Resource, UpscalePart::CloudInputs::count>, FRAME_COUNT> refs{};
        UINT base = 0;
        UINT64 bytes = 0;

        [[nodiscard]] AllocResult allocate(Context& context, std::uint64_t remainingBudget) {
            const UINT64 uploadBytes = UINT64(FRAME_COUNT) * STRIDE;
            const auto uploadDesc = bufferDesc(uploadBytes + context.reach(D3D12_HEAP_TYPE_UPLOAD), D3D12_RESOURCE_FLAG_NONE);
            const auto aligned = context.gpu->GetResourceAllocationInfo(0, 1, &uploadDesc).SizeInBytes;
            if (aligned > remainingBudget) return AllocResult::overBudget;
            upload = context.tryBuffer(uploadBytes, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_HEAP_TYPE_UPLOAD,
                                       L"Upscale cloud constants");
            if (!upload) return AllocResult::refused;
            bytes = aligned;
            return AllocResult::ok;
        }
        void bindStatic(ID3D12Device& gpu, const Descriptors& heap, UINT slotBase,
                        ID3D12Resource& snapshot, ID3D12Resource& motion) {
            base = slotBase;
            for (UINT flight = 0; flight != FRAME_COUNT; ++flight) {
                const UINT at = base + flight * SLOTS;
                gpu.CreateUnorderedAccessView(&snapshot, nullptr, nullptr, heap.cpu(at + 5));
                gpu.CreateShaderResourceView(&snapshot, nullptr, heap.cpu(at + 7));
                gpu.CreateShaderResourceView(&motion, nullptr, heap.cpu(at + 8));
            }
        }
    };

    void beginFrame() noexcept { recorded = false; }

    [[nodiscard]] bool prepare(const UpscalePart::CloudInputs& in, const Storage* storage,
                               bool hasSnapshot) noexcept {
        active = recorded = false;
        if (!in.active) return true;
        if (!hasSnapshot || !storage || !storage->upload || !in.sky || !in.high) return false;
        for (auto* image : in.images) if (!image) return false;
        inputs = in;
        active = true;
        return true;
    }

    [[nodiscard]] bool record(Context& context, List& list, const CloudMaskPrograms& programs,
                              Storage* storage, const Descriptors* heap, ID3D12Resource* snapshot,
                              ID3D12Resource* motion, D3D12_CPU_DESCRIPTOR_HANDLE maskTarget,
                              upscaling::Extent render, UINT flight, bool cut) {
        if (!active) { pending = {}; recorded = true; return false; }
        if (!storage || !storage->upload || !heap || !snapshot || !motion || !inputs.high || flight >= FRAME_COUNT)
            throw std::logic_error("Upscale cloud inputs are not ready");
        const auto values = upscaling::cloudConstants(*inputs.high, before, inputs.used, valid && !cut);
        pending = *inputs.high;
        recorded = true;
        if (!values.mode.x) return false;
        constexpr auto pixel = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        constexpr auto compute = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        constexpr auto writable = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        constexpr auto drawing = D3D12_RESOURCE_STATE_RENDER_TARGET;
        const UINT at = storage->base + flight * SLOTS;
        auto& refs = storage->refs[flight];
        for (unsigned i = 0; i != UpscalePart::CloudInputs::count; ++i) {
            if (refs[i].Get() == inputs.images[i]) continue;
            refs[i] = inputs.images[i];
            context.gpu->CreateShaderResourceView(refs[i].Get(), nullptr, heap->cpu(i ? at + i - 1 : at + 6));
        }
        {
            const Mapping mapped(*storage->upload.Get());
            std::memcpy(mapped.data() + std::size_t(flight) * STRIDE, &values, sizeof(values));
        }
        const auto address = storage->upload->GetGPUVirtualAddress() + UINT64(flight) * STRIDE;
        {
            const TimedPass pass(list, "Upscale preceding cloud drift");
            transition(list, *snapshot, compute, writable);
            ID3D12DescriptorHeap* heaps[]{heap->get()};
            list.SetDescriptorHeaps(1, heaps);
            list.SetComputeRootSignature(programs.pictureRoot.Get());
            list.SetPipelineState(programs.pictureProgram.Get());
            list.SetComputeRootConstantBufferView(0, inputs.sky);
            list.SetComputeRootConstantBufferView(1, address);
            list.SetComputeRootDescriptorTable(2, heap->gpu(at));
            list.SetComputeRootDescriptorTable(3, heap->gpu(at + 5));
            list.Dispatch((unsigned(inputs.used.x) + 7) / 8, (unsigned(inputs.used.y) + 7) / 8, 1);
        }
        {
            const TimedPass pass(list, "Upscale cloud masks");
            transition(list, *snapshot, writable, pixel);
            transition(list, *motion, drawing, pixel);
            ID3D12DescriptorHeap* heaps[]{heap->get()};
            list.SetDescriptorHeaps(1, heaps);
            list.SetGraphicsRootSignature(programs.maskRoot.Get());
            list.SetPipelineState(programs.maskProgram.Get());
            list.SetGraphicsRootConstantBufferView(0, inputs.sky);
            list.SetGraphicsRootConstantBufferView(1, address);
            list.SetGraphicsRootDescriptorTable(2, heap->gpu(at + 6));
            const D3D12_VIEWPORT viewport{0, 0, float(render.width), float(render.height), 0, 1};
            const D3D12_RECT scissor{0, 0, LONG(render.width), LONG(render.height)};
            list.RSSetViewports(1, &viewport);
            list.RSSetScissorRects(1, &scissor);
            list.OMSetRenderTargets(1, &maskTarget, FALSE, nullptr);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(3, 1, 0, 0);
            transition(list, *motion, pixel, drawing);
            transition(list, *snapshot, pixel, compute);
        }
        return true;
    }

    void submitted() noexcept {
        if (recorded) { before = pending; valid = true; recorded = false; }
    }
    void discarded() noexcept { recorded = false; }
    void reset() noexcept { valid = recorded = false; }
    void clear() noexcept { active = valid = recorded = false; inputs = {}; }

  private:
    UpscalePart::CloudInputs inputs{};
    detail::HighFrame before{}, pending{};
    bool active = false, valid = false, recorded = false;
};

} // namespace engine::gpu::d3d12
