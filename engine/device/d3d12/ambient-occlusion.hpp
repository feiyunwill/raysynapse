#pragma once
// Ambient occlusion of the D3D12 Pipeline, with Quality::ambientOcclusion only.
// Normally the camera reads the preceding field. A cold point trace can write a new
// field from prepass depth in time for the same camera pass. Root signature,
// descriptors and buffers are this pass's own. See docs/ambient-occlusion.md.

#include "../passes/occlusion.hpp"
#include "../output.hpp"
#include "pipeline.hpp"
#include <vector>

namespace engine::gpu::d3d12 {

class OcclusionPass {
  public:
    static constexpr UINT SLOTS = 1 + UINT(maxTargets); // Window, then each render target.

    // `air`: the prefix of the programs that know the clouds of an open sky, or empty.
    void create(Context& context, const std::filesystem::path& directory, const std::string& air, UINT sceneSamples, bool probes) {
        const D3D12_DESCRIPTOR_RANGE images{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        constants.Constants = {0, 0, UINT(sizeof(detail::OcclusionFrame) / 4)};
        const std::array params{constants, table(images), descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                                descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
                                descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                                descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 3),
                                descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 4)}; // Cloud shadow.
        const std::array nearest{sampler(0, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP)};
        root = signature(*context.gpu.Get(), std::span(params).first(air.empty() ? 6 : 7), nearest);
        const std::string four = sceneSamples == 4 ? "4" : "";
        const Shader horizonCs(directory / ("ambient-occlusion-horizon" + four + ".dxil"));
        const Shader filterCs(directory / ("ambient-occlusion-filter" + four + ".dxil"));
        D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
        compute.pRootSignature = root.Get();
        compute.CS = horizonCs.code();
        horizon = build(context, compute, "Create ambient occlusion horizons");
        if (probes) {
            const Shader tracedCs(directory / (air + "ambient-occlusion-traced" + four + ".dxil"));
            compute.CS = tracedCs.code();
            traced = build(context, compute, "Create traced occlusion");
            const std::array names{air + "ambient-occlusion-point-rays" + four, std::string("ambient-occlusion-point-smooth"),
                                   "ambient-occlusion-point-filter" + four};
            for (std::size_t i = 0; i < names.size(); ++i) {
                const Shader pointCs(directory / (names[i] + ".dxil"));
                compute.CS = pointCs.code();
                atPoints[i] = build(context, compute, "Create traced occlusion at light points");
            }
        }
        compute.CS = filterCs.code();
        filter = build(context, compute, "Create ambient occlusion filter");
        heap.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SLOTS * FRAME_COUNT * 2);
        views.resize(SLOTS);
        samples = sceneSamples;
    }
    // The rays pass needs neither the previous field nor the filtered output.
    // Use those two slots for the query instead of overflowing the root budget.
    void prepareContact(Context& context, const std::filesystem::path& directory, const std::string& air) {
        if (contactTried)
            return;
        const auto file = directory / (air + "ambient-occlusion-point-query" + (samples == 4 ? "4.dxil" : ".dxil"));
        if (!std::filesystem::exists(file)) {
            contactTried = true;
            return;
        }
        const D3D12_DESCRIPTOR_RANGE images{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        constants.Constants = {0, 0, UINT(sizeof(detail::OcclusionFrame) / 4)};
        const auto srv = [](UINT slot) { return descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, slot); };
        const std::array params{constants, table(images), descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                                srv(3), srv(5), srv(6), srv(7), srv(4)};
        const std::array nearest{sampler(0, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP)};
        contactRoot = signature(*context.gpu.Get(), std::span(params).first(air.empty() ? 7 : 8), nearest);
        const Shader cs(file);
        D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
        compute.pRootSignature = contactRoot.Get();
        compute.CS = cs.code();
        contactQuery = build(context, compute, "Create hardware probe contact");
        contactTried = true;
    }

    [[nodiscard]] bool ready() const { return root != nullptr; }

    // Replacing buffers drains the GPU. Only scratch can grow at the same size, preserving both fields.
    glm::vec4 prepare(Context& context, UINT slot, UINT width, UINT height, const AmbientOcclusion& settings,
                      bool cut, bool reset, const detail::OcclusionCamera& camera, bool accumulate,
                      const passes::occlusion::Choice& choice) {
        auto& view = views.at(slot);
        if (choice.source != passes::occlusion::Source::field) {
            work = {};
            return glm::vec4(0);
        }
        const passes::occlusion::Layout size(width, height, choice.rays);
        const auto allocate = [&](UINT64 bytes, bool field) {
            if (!field && view.raw)
                context.drain();
            return context.buffer(bytes, D3D12_RESOURCE_STATE_COMMON, D3D12_HEAP_TYPE_DEFAULT,
                                  field ? L"Ambient occlusion field" : L"Ambient occlusion horizons",
                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        };
        view.reserve(size, allocate, [](const Resource& buffer) {
            return passes::occlusion::Buffer{reinterpret_cast<std::uintptr_t>(buffer.Get()),
                                              buffer ? buffer->GetDesc().Width : 0};
        }, [](const Resource&) {}); // The drained resources retire by reference count.
        work = {size, view.track, settings, cut, reset, camera, accumulate, choice.early};
        return work.constant();
    }
    // The field the camera pass reads, valid after prepare returned a nonzero strength.
    [[nodiscard]] D3D12_GPU_VIRTUAL_ADDRESS field(UINT slot) const {
        const auto& view = views.at(slot);
        return view.fields[work.step.cameraField()]->GetGPUVirtualAddress();
    }
    [[nodiscard]] bool current() const { return work.step.current; }
    [[nodiscard]] bool running() const { return work.step.run; }
    [[nodiscard]] const auto& pending() const { return work; }
    void submitted(UINT slot) { work.submitted(views.at(slot).track); }

    // Depth is in DEPTH_WRITE. Motion is a render target for a cold point trace and
    // pixel-readable otherwise. Restores both states. Rebinds nothing of the caller's. A frame that names light
    // points traces from them. `clouds`: what they leave of the sun, or zeros, for programs with a prefix. Else 0.
    void record(Context& context, List& list, UINT slot, UINT flight, ID3D12Resource& depth, ID3D12Resource& motion,
                const detail::OcclusionFrame& frame, ID3D12Resource* trees, GpuAddress clouds,
                std::array<GpuAddress, 3> query) {
        auto& view = views.at(slot);
        const auto& step = work.step;
        const UINT first = (slot * FRAME_COUNT + flight) * 2;
        D3D12_SHADER_RESOURCE_VIEW_DESC z{};
        z.Format = DXGI_FORMAT_R32_FLOAT;
        z.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (samples == 4) {
            z.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        } else {
            z.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            z.Texture2D.MipLevels = 1;
        }
        context.gpu->CreateShaderResourceView(&depth, &z, heap.cpu(first));
        context.gpu->CreateShaderResourceView(&motion, nullptr, heap.cpu(first + 1));
        constexpr auto pixel = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        constexpr auto both = pixel | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        transition(list, depth, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        // The early pass has no motion history. The render target is still
        // bound for the upcoming camera pass, so restore it before drawing.
        const auto motionState = step.current ? D3D12_RESOURCE_STATE_RENDER_TARGET : pixel;
        transition(list, motion, motionState, both);
        const bool rays = work.traced();
        if (rays)
            transition(list, *trees, pixel, both);
        ID3D12DescriptorHeap* heaps[] = {heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        const bool inlineRays = work.size.points && query[0] && contactQuery;
        bool bound = false;
        work.record(horizon, traced, filter, inlineRays ? contactQuery : atPoints[0], atPoints[1], atPoints[2],
                    true, [&](const Pipeline& program, glm::uvec3 groups, bool firstPass, bool last) {
            const bool hardware = firstPass && inlineRays;
            if (!bound) {
                list.SetComputeRootSignature(hardware ? contactRoot.Get() : root.Get());
                list.SetComputeRoot32BitConstants(0, sizeof(frame) / 4, &frame, 0);
                list.SetComputeRootDescriptorTable(1, heap.gpu(first));
                list.SetComputeRootUnorderedAccessView(2, view.raw->GetGPUVirtualAddress());
                if (hardware) {
                    list.SetComputeRootShaderResourceView(3, trees->GetGPUVirtualAddress());
                    for (UINT i = 0; i < 3; ++i)
                        list.SetComputeRootShaderResourceView(4 + i, query[i]);
                    if (clouds)
                        list.SetComputeRootShaderResourceView(7, clouds);
                } else {
                    list.SetComputeRootShaderResourceView(3, view.fields[step.read]->GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(4, view.fields[step.write]->GetGPUVirtualAddress());
                    if (rays)
                        list.SetComputeRootShaderResourceView(5, trees->GetGPUVirtualAddress());
                    if (rays && clouds)
                        list.SetComputeRootShaderResourceView(6, clouds);
                    bound = true;
                }
            }
            list.SetPipelineState(program.Get());
            list.Dispatch(groups.x, groups.y, groups.z);
            if (!last)
                uavBarrier(list, *view.raw.Get());
        });
        if (step.current)
            transition(list, *view.fields[step.write].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, pixel);
        else
            uavBarrier(list, *view.fields[step.write].Get());
        transition(list, motion, both, motionState);
        if (rays)
            transition(list, *trees, both, pixel);
        transition(list, depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        // Buffers decay to COMMON when the list finishes, so every list starts there.
    }
    // The view's buffers and history. Only while no submitted list can use them.
    void release(UINT slot) { views.at(slot) = {}; }
    [[nodiscard]] UINT64 bytes(UINT slot) const { return views.at(slot).bytes; }

  private:
    using View = passes::occlusion::Storage<Resource>;
    static void uavBarrier(List& list, ID3D12Resource& resource) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = &resource;
        list.ResourceBarrier(1, &barrier);
    }
    ComPtr<ID3D12RootSignature> root;
    Pipeline horizon, traced, filter, contactQuery;
    ComPtr<ID3D12RootSignature> contactRoot;
    bool contactTried = false;
    std::array<Pipeline, 3> atPoints; // Rays, smoothing and the filter from light points.
    Descriptors heap;
    std::vector<View> views;
    passes::occlusion::Work work; // Of the view being recorded.
    UINT samples = 1;
};

} // namespace engine::gpu::d3d12
