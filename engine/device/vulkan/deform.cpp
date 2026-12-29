// SPDX-License-Identifier: MIT
#include "deform.hpp"
#include <algorithm>
#include <cstring>

namespace engine::gpu::vk {
namespace {
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
constexpr size_t vertex = sizeof(render::Vertex);
} // namespace

Deform::Deform(Context& ctx, const Config& config, const Quality& quality, const render::Scene& scene,
               const detail::SkinUpload& skin)
    : actors(quality.skinning), destination(skin.offset()) {
    if (actors && quality.computeBend)
        throw std::invalid_argument("GPU skinning and bends cannot share the deformation tail");
    if (actors) {
        actors->associate(scene);
        if (!actors->editable() && (!actors->vertices() || !actors->joints()))
            throw std::invalid_argument("Empty Vulkan skinning allocation");
        if (!actors->vertices())
            return;
    }
    const auto source = skin.bindPose();
    vertices = source.size();
    if (!vertices || (actors && vertices != actors->vertices()))
        throw std::invalid_argument("The Vulkan deformation tail must cover the bind pose");
    const auto& limits = ctx.properties.limits;
    const auto bytes = source.size_bytes();
    const auto weights = actors ? actors->influences().size_bytes() : 0;
    const auto rows = actors ? actors->joints() * 2 * render::Skinning::JOINT_FLOATS * sizeof(float) : 0;
    if (bytes > limits.maxStorageBufferRange || weights > limits.maxStorageBufferRange ||
        rows > limits.maxStorageBufferRange || (vertices + 127) / 128 > limits.maxComputeWorkGroupCount[0] ||
        limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128 ||
        limits.maxPerStageDescriptorStorageBuffers < (actors ? 4u : 2u))
        throw std::length_error("Deformation tail exceeds Vulkan compute or storage limits");
    // Uniform offsets are powers of two on Vulkan. Bends dispatch only once.
    stride = actors ? (std::max)(sizeof(render::SkinProfile), size_t(limits.minUniformBufferOffsetAlignment))
                    : sizeof(render::BendProfile);
    rest = Buffer(ctx, bytes, usage);
    rest.write(actors ? actors->rest().data() : source.data(), bytes);
    result = Buffer(ctx, bytes, usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Buffer::Placement::local);
    std::vector<Slot> slots{{0, uniform, compute}, {1, storage, compute}, {2, storage, compute}};
    if (actors) {
        influences = Buffer(ctx, weights, usage);
        influences.write(actors->influences().data(), weights);
        seen = actors->layout();
        palette = Buffer(ctx, rows, usage);
        slots.push_back({3, storage, compute});
        slots.push_back({4, storage, compute});
    }
    const auto device = ctx.device;
    bindings = descriptorLayout(device, slots);
    layout = pipelineLayout(device, {bindings});
    const auto module = shader(device, config.shaderDirectory / (actors ? "skin.spv" : "bend.spv"));
    program = computePipeline(device, layout, module);
    pool = descriptorPool(device, 1, {{storage, actors ? 4u : 2u}, {uniform, 1}});
    set = allocate(device, pool, bindings);
    bindBuffer(device, set, 1, storage, rest);
    if (actors) {
        bindBuffer(device, set, 2, storage, influences);
        bindBuffer(device, set, 3, storage, palette);
    }
    bindBuffer(device, set, actors ? 4u : 2u, storage, result);
    reserve(ctx, 1);
}

void Deform::reserve(Context& ctx, size_t count) {
    if (count > UINT32_MAX / stride)
        throw std::length_error("Too many visible skinning runs");
    if (profiles.size >= count * stride)
        return;
    profiles = Buffer(ctx, count * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    const VkDescriptorBufferInfo range{profiles.buffer, 0,
                                       actors ? sizeof(render::SkinProfile) : sizeof(render::BendProfile)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.descriptorCount = 1;
    write.descriptorType = uniform;
    write.pBufferInfo = &range;
    vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
}

void Deform::prepare(Context& ctx, const detail::SkinUpload& skin, const render::BendProfile& bend,
                     const render::SkinNeed& need, const Effects& effects, bool reset, bool share) {
    dispatches.clear();
    planned = false;
    if (actors && vertices != actors->vertices())
        throw std::invalid_argument("Call Pipeline::edit after changing the Vulkan skinning setup");
    if (!vertices)
        return;
    (void)skin.bindPose();
    if (!actors) {
        (void)bend.groups(vertices, vertices);
        profiles.write(&bend, sizeof(bend));
        dispatches.push_back({bend.outputBase, bend.count});
        return;
    }
    auto job = actors->profile(effects.packedMotion, effects.firstPackedDraw);
    if (share)
        return;
    const auto plan = history.plan(*actors, job, reset, false, &need, true);
    planned = true;
    if (!plan.dispatch)
        return;
    // Reshaping an actor can change the rest pose between edits. Copy only
    // ranges whose revision changed since this device's previous upload.
    if (seen != actors->layout()) {
        const auto upload = [&](uint32_t first, uint32_t count) {
            if (first >= vertices)
                return;
            const auto n = (std::min)(size_t(count), vertices - first);
            rest.write(actors->rest().data() + first, n * vertex, first * vertex);
            constexpr auto weight = sizeof(render::SkinInfluence);
            influences.write(actors->influences().data() + first, n * weight, first * weight);
        };
        if (!actors->changes(seen, upload))
            upload(0, uint32_t(vertices));
        seen = actors->layout();
    }
    reserve(ctx, plan.runs.size());
    const auto half = plan.current.size_bytes();
    palette.write(plan.current.data(), half);
    if (!plan.prior.empty())
        palette.write(plan.prior.data(), half, half);
    dispatches.assign(plan.runs.begin(), plan.runs.end());
    packed.resize(dispatches.size() * stride);
    const auto motion = job.motion;
    for (size_t i = 0; i < dispatches.size(); ++i) {
        job.motion = motion | (i < plan.kept ? 2u : 0u);
        job.first = dispatches[i].first;
        job.count = dispatches[i].count;
        std::memcpy(packed.data() + i * stride, &job, sizeof(job));
    }
    profiles.write(packed.data(), packed.size());
}

void Deform::encode(VkCommandBuffer cmd, const Buffer& target) const {
    if (dispatches.empty())
        return;
    if (destination > target.size || result.size > target.size - destination)
        throw std::logic_error("Deformation tail lies outside the uploaded geometry");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program);
    for (size_t i = 0; i < dispatches.size(); ++i) {
        const auto offset = uint32_t(i * stride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 1, &offset);
        vkCmdDispatch(cmd, (dispatches[i].count + 127u) / 128u, 1, 1);
    }
    VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ready,
                         0, nullptr, 0, nullptr);
    for (const auto& run : dispatches) {
        const VkBufferCopy copy{run.first * vertex, destination + run.first * vertex, run.count * vertex};
        vkCmdCopyBuffer(cmd, result.buffer, target.buffer, 1, &copy);
    }
    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1,
                         &ready, 0, nullptr, 0, nullptr);
}

void Deform::committed() {
    if (planned)
        history.committed();
    dispatches.clear();
}
uint64_t Deform::skinBytes() const {
    return actors ? rest.size + influences.size + result.size : 0;
}
} // namespace engine::gpu::vk
