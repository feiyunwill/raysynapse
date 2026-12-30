// SPDX-License-Identifier: MIT
#include "bend.hpp"
#include "../passes/deform.hpp"

namespace engine::gpu::d3d12 {
void BendPass::encode(List& list, ID3D12Resource& destination, UINT64 offset, const render::BendProfile& job,
                      bool reuseScratch) const {
    const passes::deform::Bend work(job, vertices, capacity, offset, destination.GetDesc().Width);
    // Buffers decay to COMMON between direct queue submissions. Order
    // repeated use in one submission after the previous range copy.
    if (reuseScratch)
        transition(list, *scratch.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list.SetComputeRootSignature(root.Get());
    list.SetPipelineState(pipeline.Get());
    list.SetComputeRoot32BitConstants(0, sizeof(job) / 4, &job, 0);
    list.SetComputeRootShaderResourceView(1, bind->GetGPUVirtualAddress());
    list.SetComputeRootUnorderedAccessView(2, scratch->GetGPUVirtualAddress());
    list.Dispatch(work.groups, 1, 1);
    transition(list, *scratch.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list.CopyBufferRegion(&destination, work.copy.destination, scratch.Get(), work.copy.source,
                          work.copy.bytes);
}
} // namespace engine::gpu::d3d12
