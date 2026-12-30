// SPDX-License-Identifier: MIT
#include "bend.hpp"
#include "../passes/deform.hpp"

namespace engine::webgpu {
void BendPass::encode(const wgpu::Queue& queue, const wgpu::CommandEncoder& encoder,
                      const wgpu::Buffer& destination, size_t field, size_t offset,
                      const render::BendProfile& job) const {
    const auto& slot = slots.at(field);
    const gpu::passes::deform::Bend work(job, vertices, capacity, offset, destination.GetSize());
    queue.WriteBuffer(slot.field, 0, &job, sizeof(job));
    auto pass = beginPass(encoder, wgpu::ComputePassDescriptor{.label = "Bend"});
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, slot.group);
    pass.DispatchWorkgroups(work.groups, 1, 1);
    pass.End();
    encoder.CopyBufferToBuffer(output, work.copy.source, destination, work.copy.destination, work.copy.bytes);
}
} // namespace engine::webgpu
