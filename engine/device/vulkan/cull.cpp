// SPDX-License-Identifier: MIT
#include "cull.hpp"
#include "../../render/console.hpp"

namespace engine::gpu::vk {
static_assert(sizeof(cull::Indexed) == sizeof(VkDrawIndexedIndirectCommand));
static_assert(offsetof(cull::Indexed, firstInstance) ==
              offsetof(VkDrawIndexedIndirectCommand, firstInstance));

CullPass::CullPass(Context& context, const std::filesystem::path& shaderDirectory,
                   const render::Scene& source, const Buffer& instances,
                   std::span<const render::Draw> uploaded)
    : scene(&source), draws(uploaded), capacity(source.draws.size()) {
    if (draws.size() != capacity || instances.size < capacity * sizeof(render::Instance))
        throw std::invalid_argument("Invalid Vulkan culling capacity or instance buffer");
    if (!capacity)
        return;
    const auto& limits = context.properties.limits;
    const auto maxBytes = limits.maxStorageBufferRange;
    if (!context.features.drawIndirectFirstInstance) {
        render::writeLog(render::LogLevel::warning, "Vulkan",
                         "Culling on the CPU because drawIndirectFirstInstance is unavailable");
        return;
    }
    if (capacity > cull::MAX_COMMANDS || instances.size > maxBytes ||
        capacity * sizeof(cull::Bounds) > maxBytes || capacity * sizeof(cull::Command) > maxBytes ||
        capacity * sizeof(cull::Indexed) > maxBytes ||
        cull::groups(capacity) > limits.maxComputeWorkGroupCount[0] ||
        cull::GROUP > limits.maxComputeWorkGroupSize[0] ||
        cull::GROUP > limits.maxComputeWorkGroupInvocations ||
        limits.maxPerStageDescriptorStorageBuffers < 4) {
        render::writeLog(render::LogLevel::warning, "Vulkan",
                         "Culling on the CPU because the scene exceeds GPU limits");
        return;
    }

    const auto device = context.device;
    const auto module = shader(device, shaderDirectory / "cull.spv");
    constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings = descriptorLayout(device, {{0, uniform, compute},
                                         {1, storage, compute},
                                         {2, storage, compute},
                                         {3, storage, compute},
                                         {4, storage, compute}});
    layout = pipelineLayout(device, {bindings});
    program = computePipeline(context, layout, module);

    params = Buffer(context, sizeof(cull::Params), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    bounds = Buffer(context, capacity * sizeof(cull::Bounds), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    commands = Buffer(context, capacity * sizeof(cull::Command), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    arguments = Buffer(context, capacity * sizeof(cull::Indexed),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                       Buffer::Placement::local);
    pool = descriptorPool(device, 1, {{uniform, 1}, {storage, 4}});
    set = allocate(device, pool, bindings);
    bindBuffer(device, set, 0, uniform, params);
    bindBuffer(device, set, 1, storage, instances);
    bindBuffer(device, set, 2, storage, bounds);
    bindBuffer(device, set, 3, storage, commands);
    bindBuffer(device, set, 4, storage, arguments);
}

std::span<const unsigned> CullPass::prepare(const render::FramePacket<>& packet, unsigned firstSkinDraw,
                                          bool instanceRuns) {
    active = false;
    groups = 0;
    if (packet.instances.size() != capacity)
        throw std::invalid_argument("Rebuild the Vulkan device after scene topology changes");
    const auto warn = [] {
        render::writeLog(render::LogLevel::warning, "Vulkan",
                         "Culling on the CPU because the packet exceeds indirect command capacity");
    };
    if (!selection.prepare(scene->draws, draws, packet.opaque, firstSkinDraw, capacity, instanceRuns,
                           program.value != VK_NULL_HANDLE, warn))
        return selection.survivors(packet.view.viewProjection, packet.instances, packet.opaque);
    if (!commandCount())
        return {};
    // A command may cover several IDs. The batch validates the full selection
    // and records indirect draws from the plan's material runs.
    active = true;
    return packet.opaque;
}

void CullPass::upload(const glm::mat4& viewProjection) {
    const auto work = selection.dispatch(viewProjection, cull::FIRST_INSTANCE_ID, capacity,
                                         {params.size, bounds.size, commands.size, arguments.size});
    params.write(&work.params, sizeof(work.params));
    if (revision != selection.revision) {
        bounds.write(selection.table.data(), work.boundsBytes);
        revision = selection.revision;
    }
    commands.write(selection.plan.commands.data(), work.commandBytes);
    groups = work.groups;
    written = work.argumentBytes;
}

void CullPass::encode(VkCommandBuffer cmd) const {
    if (!active)
        return;
    if (!groups)
        throw std::logic_error("Missing Vulkan culling upload");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd, groups, 1, 1);
    const VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                      nullptr,
                                      VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      arguments.buffer,
                                      0,
                                      written};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 0,
                         nullptr, 1, &ready, 0, nullptr);
}
} // namespace engine::gpu::vk
