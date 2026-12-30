// SPDX-License-Identifier: MIT
#include "cull.hpp"
#include "../passes/cull.hpp"

namespace engine::webgpu {

struct CullPass::State {
  gpu::passes::Cull selection;
  gpu::passes::Cull::Buffers room{};
};

CullPass::CullPass() = default;
CullPass::~CullPass() = default;

// Allocate once on opt-in. The installed capability check stays independent
// of the renderer's private scheduling and resource validation headers.
void CullPass::configure(const render::Scene &scene) {
  auto next = std::make_unique<State>();
  if (pipeline)
    next->room = {params.GetSize(), bounds.GetSize(), list.GetSize(),
                  args.GetSize()};
  capacity = scene.draws.size();
  source = &scene;
  state = std::move(next);
}

const gpu::cull::Plan &CullPass::selected() const noexcept {
  static const gpu::cull::Plan empty;
  return state ? state->selection.plan : empty;
}

bool CullPass::prepare(std::span<const render::Draw> draws,
                       std::span<const unsigned> ids, bool instanceRuns,
                       uint32_t firstSkinned) {
  if (!enabled())
    throw std::logic_error("Enable Config::gpuCulling for gpuDriven frames");
  return state->selection.prepare(
      source->draws, draws, ids, firstSkinned, capacity, instanceRuns, onGpu(),
      [] {
        std::fprintf(
            stderr,
            "GPU culling capacity exceeded. Culling this frame on the host.\n");
      });
}

std::span<const unsigned>
CullPass::survivors(const glm::mat4 &viewProjection,
                    std::span<const render::Instance> instances,
                    std::span<const unsigned> ids) {
  if (!state)
    throw std::logic_error("Enable culling before selecting host draws");
  return state->selection.survivors(viewProjection, instances, ids);
}

// Queue writes precede this submission and follow every earlier one.
void CullPass::encode(const wgpu::Queue &queue,
                      const wgpu::CommandEncoder &encoder,
                      const glm::mat4 &viewProjection, size_t instanceCount) {
  if (!onGpu())
    throw std::logic_error("GPU culling unavailable");
  auto &selection = state->selection;
  const auto work = selection.dispatch(
      viewProjection, gpu::cull::FIRST_INSTANCE_ID, instanceCount, state->room);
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

} // namespace engine::webgpu
