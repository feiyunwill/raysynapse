#pragma once
// Bloom pyramid of the D3D12 Pipeline (Finish::bloomFilter pyramid). Exists only with
// Quality::bloomPyramid. Reads a view's linear image from the output pass and leaves
// the sum of every level at half the view's size for the display pass. Linear, so it
// conserves light. See shaders/bloom.slang and docs/finish.md#bloom-pyramid.

#include "../passes/bloom.hpp"
#include "pipeline.hpp"
#include <array>
#include <vector>

namespace engine::gpu::d3d12 {

class BloomPyramid {
  public:
    using Bloom = passes::output::Bloom;
    static constexpr UINT PASSES = Bloom::capacity;
    static constexpr UINT PER_PASS = 3;            // Source, detail, target.

    void create(Context& context, const std::filesystem::path& directory, UINT slots) {
        const D3D12_DESCRIPTOR_RANGE reads{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
        const D3D12_DESCRIPTOR_RANGE writes{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        constants.Constants = {0, 0, 8};
        const std::array params{constants, table(reads), table(writes)};
        const std::array samplers{sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_MIRROR)};
        root = signature(*context.gpu.Get(), params, samplers);
        const Shader downCs(directory / "bloom-down.dxil"), upCs(directory / "bloom-up.dxil");
        D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
        compute.pRootSignature = root.Get();
        compute.CS = downCs.code();
        down = build(context, compute, "Create bloom downsample");
        compute.CS = upCs.code();
        up = build(context, compute, "Create bloom upsample");
        heap.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, slots * PASSES * PER_PASS);
        views.resize(slots);
    }
    [[nodiscard]] bool ready() const { return root != nullptr; }

    // Images for a view of this size, made on first use and again when the size or
    // the linear image changes. Writes the SRV of the level sum to sum. Replacing
    // images of another size drains the GPU.
    void prepare(Context& context, UINT slot, ID3D12Resource& linear, UINT width, UINT height,
                 D3D12_CPU_DESCRIPTOR_HANDLE sum) {
        auto& v = views.at(slot);
        if (v.plan.matches(width, height) && v.source.Get() == &linear)
            return;
        if (!v.plan.matches(width, height)) {
            if (!v.images.empty())
                context.drain();
            View next{.plan = Bloom({width, height})};
            next.images.reserve(next.plan.steps().size());
            for (const auto& step : next.plan.steps()) {
                const auto desc = imageDesc(step.to.width, step.to.height, FORMAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                next.images.push_back(context.create(desc, READABLE, D3D12_HEAP_TYPE_DEFAULT,
                                                     step.up() ? L"Bloom sum" : L"Bloom level"));
            }
            v = std::move(next);
        }
        v.source = &linear;
        const auto input = [&](UINT index) -> ID3D12Resource& {
            return index == Bloom::picture ? linear : *v.images[index].Get();
        };
        for (const auto& step : v.plan.steps()) {
            srv(context, slot, step.index, 0, input(step.source));
            srv(context, slot, step.index, 1, input(step.detail));
            uav(context, slot, step.index, *v.images[step.index].Get());
        }
        context.gpu->CreateShaderResourceView(v.images.back().Get(), nullptr, sum);
    }
    // Only while no submitted list can read the slot's images.
    void release(UINT slot) { views.at(slot) = {}; }

    // The linear image must be readable by shaders. Leaves every level readable.
    // Sets this pass's descriptor heap: the caller sets its own again afterwards.
    void record(List& list, UINT slot) {
        auto& v = views.at(slot);
        ID3D12DescriptorHeap* heaps[] = {heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        list.SetComputeRootSignature(root.Get());
        for (const auto& step : v.plan.steps())
            dispatch(list, slot, step, *v.images[step.index].Get());
    }

  private:
    static constexpr DXGI_FORMAT FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
    static constexpr auto READABLE =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    struct View {
        Bloom plan;
        // The linear image the descriptors read. Held, so a freed image's address is never
        // mistaken for its replacement.
        Resource source;
        std::vector<Resource> images;
    };
    [[nodiscard]] UINT index(UINT slot, UINT pass, UINT k) const { return (slot * PASSES + pass) * PER_PASS + k; }
    void srv(Context& context, UINT slot, UINT pass, UINT k, ID3D12Resource& image) {
        context.gpu->CreateShaderResourceView(&image, nullptr, heap.cpu(index(slot, pass, k)));
    }
    void uav(Context& context, UINT slot, UINT pass, ID3D12Resource& image) {
        context.gpu->CreateUnorderedAccessView(&image, nullptr, nullptr, heap.cpu(index(slot, pass, 2)));
    }
    void dispatch(List& list, UINT slot, const Bloom::Step& step, ID3D12Resource& image) {
        const auto constants = step.constants();
        const auto groups = step.groups();
        transition(list, image, READABLE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list.SetPipelineState(step.up() ? up.Get() : down.Get());
        list.SetComputeRoot32BitConstants(0, 8, constants.data(), 0);
        list.SetComputeRootDescriptorTable(1, heap.gpu(index(slot, step.index, 0)));
        list.SetComputeRootDescriptorTable(2, heap.gpu(index(slot, step.index, 2)));
        list.Dispatch(groups.width, groups.height, 1);
        transition(list, image, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, READABLE);
    }
    ComPtr<ID3D12RootSignature> root;
    Pipeline down, up;
    Descriptors heap;
    std::vector<View> views;
};

} // namespace engine::gpu::d3d12
