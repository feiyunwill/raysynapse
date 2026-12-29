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

std::span<const unsigned> CullPass::prepare(const render::FramePacket<>& packet, unsigned firstSkinDraw) {
    active = false;
    if (scene->draws.size() != capacity || packet.instances.size() != capacity)
        throw std::invalid_argument("Rebuild the Vulkan device after scene topology changes");
    if (cull::refresh(scene->draws, firstSkinDraw, table))
        dirty = true;
    // Bounds follow animation, while index ranges stay tied to the uploaded geometry.
    if (!program.value || !plan.build(draws, packet.opaque, scene->instanceRuns, capacity)) {
        if (program.value && !warned) {
            render::writeLog(render::LogLevel::warning, "Vulkan",
                             "Culling on the CPU because the packet exceeds indirect command capacity");
            warned = true;
        }
        cull::filter(packet.view.viewProjection, packet.instances, table, packet.opaque, selected);
        return selected;
    }
    const auto count = plan.commands.size();
    if (!count)
        return {};
    const auto frame = cull::params(packet.view.viewProjection, count, cull::FIRST_INSTANCE_ID, capacity);
    params.write(&frame, sizeof(frame));
    if (dirty) {
        bounds.write(table.data(), table.size() * sizeof(cull::Bounds));
        dirty = false;
    }
    commands.write(plan.commands.data(), count * sizeof(cull::Command));
    if (count != packet.opaque.size()) {
        selected.clear();
        selected.reserve(count);
        for (const auto& command : plan.commands)
            selected.push_back(command.id);
        active = true;
        return selected;
    }
    active = true;
    return packet.opaque;
}

void CullPass::encode(VkCommandBuffer cmd) const {
    if (!active)
        return;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd, cull::groups(plan.commands.size()), 1, 1);
    const VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                      nullptr,
                                      VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      arguments.buffer,
                                      0,
                                      plan.commands.size() * sizeof(cull::Indexed)};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 0,
                         nullptr, 1, &ready, 0, nullptr);
}

void CullPass::draw(VkCommandBuffer cmd, size_t index) const {
    if (!active || index >= plan.commands.size())
        throw std::out_of_range("Invalid Vulkan indirect draw index");
    // One command per binding works even without multiDrawIndirect.
    vkCmdDrawIndexedIndirect(cmd, arguments.buffer, index * sizeof(cull::Indexed), 1, sizeof(cull::Indexed));
}
} // namespace engine::gpu::vk
