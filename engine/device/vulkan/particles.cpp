// SPDX-License-Identifier: MIT
#include "particles.hpp"
#include "graphics.hpp"
#include "pass-timing.hpp"

#include <algorithm>
#include <limits>

namespace engine::gpu::vk {
namespace {
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto dynamic = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto writable =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

void visible(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags write, VkPipelineStageFlags dst,
             VkAccessFlags read) {
    const VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, write, read};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void copy(VkCommandBuffer cmd, const Buffer& from, const Buffer& to, VkDeviceSize bytes,
          VkDeviceSize offset = 0) {
    const VkBufferCopy region{0, offset, bytes};
    vkCmdCopyBuffer(cmd, from.buffer, to.buffer, 1, &region);
}

} // namespace

struct ParticleBatch::State {
    Context& context;
    unsigned count, triangleBudget;
    float delta;
    bool interactions, moving;
    unsigned clock = 0;
    bool sorted = false, interacting = false, pending = false;
    particle::InteractionPlan plan;
    Buffer slots, order, args, events, rules, constants;
    std::shared_ptr<const Buffer> velocity;
    SetLayout bindings;
    Layout layout;
    Pool descriptors;
    VkDescriptorSet set{};
    std::array<Program, particle::entries.size()> programs;
    Program contact;
    uint32_t stride{};

    State(Context& ctx, const std::filesystem::path& directory, unsigned capacity, float dt, bool extra,
          unsigned maximum, bool motion)
        : context(ctx), count(capacity), triangleBudget(maximum), delta(dt), interactions(extra),
          moving(motion) {
        if (moving && !interactions)
            throw std::invalid_argument("Moving contacts require particleInteract");
        if (!std::isnormal(delta) || delta <= 0 || delta > 1)
            throw std::invalid_argument("Particle step must be positive and at most one second");
        const auto sizes = particle::layout(count, true);
        const auto ruleBytes =
            particle::InteractionPlan::recordLimit(maximum, moving) * sizeof(particle::Vec4);
        if (!count)
            return;
        const auto& limits = ctx.properties.limits;
        const unsigned stores = interactions ? 6 : 4;
        if (limits.maxComputeWorkGroupInvocations < particle::BLOCK ||
            limits.maxComputeWorkGroupSize[0] < particle::BLOCK ||
            limits.maxComputeWorkGroupCount[0] < sizes.groups ||
            stores > limits.maxPerStageDescriptorStorageBuffers ||
            stores > limits.maxDescriptorSetStorageBuffers || stores + 1 > limits.maxPerStageResources ||
            !limits.maxDescriptorSetUniformBuffersDynamic ||
            sizeof(particle::Frame) > limits.maxUniformBufferRange ||
            sizes.particleBytes > limits.maxStorageBufferRange ||
            sizes.keyBytes > limits.maxStorageBufferRange ||
            (interactions && ruleBytes > limits.maxStorageBufferRange))
            throw std::runtime_error("Particle batch exceeds Vulkan compute or descriptor limits");
        const auto alignment = limits.minUniformBufferOffsetAlignment;
        const auto spacing = ((sizeof(particle::Frame) + alignment - 1) / alignment) * alignment;
        if (spacing > UINT32_MAX / particle::SNAPSHOTS)
            throw std::runtime_error("Particle uniforms exceed Vulkan dynamic offsets");
        stride = uint32_t(spacing);
        const auto device = ctx.device;
        std::vector<Slot> slotsUsed{{0, dynamic, compute},
                                    {1, storage, compute},
                                    {3, storage, compute},
                                    {4, storage, compute},
                                    {6, storage, compute}};
        if (interactions) {
            slotsUsed.push_back({2, storage, compute});
            slotsUsed.push_back({5, storage, compute});
        }
        bindings = descriptorLayout(device, slotsUsed);
        layout = pipelineLayout(device, {bindings});
        const auto load = [&](std::string_view entry) {
            return computePipeline(ctx, layout, shader(device, directory / (std::string(entry) + ".spv")));
        };
        for (size_t i = 0; i < particle::entries.size(); ++i)
            programs[i] = load(particle::entries[i]);
        if (interactions)
            contact = load(particle::interactionEntry);
        descriptors = descriptorPool(device, 1, {{dynamic, 1}, {storage, stores}});
        set = allocate(device, descriptors, bindings);
        slots = Buffer(ctx, sizes.particleBytes, writable, Buffer::Placement::local);
        order = Buffer(ctx, sizes.keyBytes, writable, Buffer::Placement::local);
        args = Buffer(ctx, sizeof(VkDrawIndirectCommand), writable | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                      Buffer::Placement::local);
        constants = Buffer(ctx, stride * particle::SNAPSHOTS,
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        bindBuffer(device, set, 0, dynamic, constants, 0, sizeof(particle::Frame));
        bindBuffer(device, set, 3, storage, slots);
        bindBuffer(device, set, 4, storage, order);
        bindBuffer(device, set, 6, storage, args);
        if (interactions) {
            events = Buffer(ctx, (moving ? 32ull : 16ull) * count, writable, Buffer::Placement::local);
            rules = Buffer(ctx, ruleBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            bindBuffer(device, set, 2, storage, rules);
            bindBuffer(device, set, 5, storage, events);
        }
    }

    particle::Frame frame(const ParticleInput& input) const {
        const particle::BatchState batch{count, clock, delta, interacting, plan.shape, plan.friction, plan.nodes};
        return particle::batchFrame(input, batch, [&](const ParticleFlow& flow) {
            if (!flow.buffer || !flow.buffer->storageOn(context))
                throw std::invalid_argument("Particle flow requires a storage buffer on this device");
            const auto& buffer = *flow.buffer;
            if (buffer.buffer == slots.buffer || buffer.buffer == order.buffer ||
                buffer.buffer == args.buffer || buffer.buffer == events.buffer ||
                buffer.buffer == rules.buffer || buffer.buffer == constants.buffer)
                throw std::invalid_argument("Particle flow cannot alias batch buffers");
            return (std::min)(buffer.size, VkDeviceSize(context.properties.limits.maxStorageBufferRange)) /
                   sizeof(particle::Vec4);
        });
    }
};

ParticleBatch::ParticleBatch(Context& ctx, const std::filesystem::path& directory, unsigned capacity,
                             float dt, bool interactions, unsigned maxTriangles, bool moving)
    : state(std::make_unique<State>(ctx, directory, capacity, dt, interactions, maxTriangles, moving)) {}

ParticleBatch::~ParticleBatch() {
    try {
        state->context.wait();
    } catch (...) { /* Destruction after device loss. */
    }
}

unsigned ParticleBatch::tick() const noexcept {
    return state->clock;
}
unsigned ParticleBatch::roots() const noexcept {
    return state->interacting ? unsigned(state->plan.shape[0]) : state->count;
}
bool ParticleBatch::ready() const noexcept {
    return state->sorted;
}
VkBuffer ParticleBatch::pool() const noexcept {
    return state->slots.buffer;
}
VkBuffer ParticleBatch::order() const noexcept {
    return state->order.buffer;
}
VkBuffer ParticleBatch::arguments() const noexcept {
    return state->args.buffer;
}
VkBuffer ParticleBatch::eventCounters() const noexcept {
    return state->interacting ? state->events.buffer : VK_NULL_HANDLE;
}

void ParticleBatch::reset() noexcept {
    state->clock = 0;
    state->pending = state->sorted = false;
}

void ParticleBatch::setInteractions(std::span<const particle::Triangle> mesh,
                                    std::span<const particle::Child> chain, float friction) {
    auto& p = *state;
    if (!p.interactions)
        throw std::invalid_argument("Stage particleInteract and enable interactions at creation");
    if (mesh.size() > p.triangleBudget)
        throw std::invalid_argument("Increase maxTriangles at batch creation");
    auto plan = particle::InteractionPlan::make(p.count, mesh, chain, friction);
    const bool active = !mesh.empty() || !chain.empty();
    if (active && p.count) {
        p.context.wait();
        p.rules.write(plan.records.data(), plan.records.size() * sizeof(particle::Vec4));
    }
    p.plan = std::move(plan);
    p.interacting = active;
    reset();
}

void ParticleBatch::setMovingCollider(std::span<const particle::Triangle> before,
                                      std::span<const particle::Triangle> after) {
    auto& p = *state;
    if (!p.moving || !p.interacting)
        throw std::invalid_argument("Enable moving particles and install the triangle mesh first");
    p.plan.updatePoses(before, after);
    if (p.count) {
        p.context.wait();
        constexpr auto first = particle::InteractionPlan::firstTriangle;
        p.rules.write(p.plan.records.data() + first, (p.plan.records.size() - first) * sizeof(particle::Vec4),
                      first * sizeof(particle::Vec4));
    }
    p.pending = true;
}

void ParticleBatch::load(std::span<const particle::Particle> records) {
    auto& p = *state;
    particle::validateRecords(records, roots());
    if (!p.count)
        return;
    std::vector<particle::Particle> initial(p.count);
    std::copy(records.begin(), records.end(), initial.begin());
    for (size_t i = records.size(); i < initial.size(); ++i)
        initial[i].positionAge[3] = -1;
    Buffer upload(p.context, p.slots.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    upload.write(initial.data(), initial.size() * sizeof(particle::Particle));
    const auto cmd = p.context.begin();
    copy(cmd, upload, p.slots, p.slots.size);
    if (p.interacting)
        vkCmdFillBuffer(cmd, p.events.buffer, 0, VK_WHOLE_SIZE, 0);
    visible(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    p.context.submit();
    p.context.wait();
    p.sorted = false;
    p.clock = 1;
}

bool ParticleBatch::run(const ParticleInput& input) {
    auto& p = *state;
    auto params = p.frame(input);
    const auto update = particle::batchUpdate(p.count, p.clock, input.steps);
    if (!update.tick)
        return false;
    const auto cmd = p.context.begin();
    p.velocity = input.flow ? input.flow->buffer : nullptr;
    // The disabled flow branch still requires a valid read-only descriptor.
    VkDeviceSize bytes = sizeof(particle::Vec4);
    if (input.flow)
        for (auto n : input.flow->grid)
            bytes *= n;
    bindBuffer(p.context.device, p.set, 1, storage, p.velocity ? *p.velocity : p.constants, 0, bytes);
    visible(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    bool previous = false;
    particle::scheduleBatch(p.count, input.steps, p.interacting, [&](particle::BatchDispatch batch) {
        if (previous)
            visible(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const uint32_t offset = batch.snapshot * p.stride;
        if (batch.upload) {
            particle::setSnapshot(params, batch, p.clock, p.delta, p.moving, p.pending);
            p.constants.write(&params, sizeof(params), offset);
        }
        const auto& program = batch.interaction ? p.contact : p.programs[unsigned(batch.command.pass)];
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 1, &offset);
        vkCmdDispatch(cmd, batch.command.groups, 1, 1);
        previous = true;
    });
    visible(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    // A diagnostic can throw after the native queue has accepted the work.
    trackSubmission(p.context, [&] { p.context.submit(); },
                    [&](uint64_t, bool) { update.accepted(p.clock, p.pending, p.sorted); }, [] {});
    return true;
}

void ParticleBatch::bind(VkDescriptorSet set, unsigned poolBinding, unsigned orderBinding) const {
    const auto& p = *state;
    if (!set || poolBinding == orderBinding || !p.count)
        throw std::invalid_argument("Bind a nonempty particle batch to two distinct storage slots");
    bindBuffer(p.context.device, set, poolBinding, storage, p.slots);
    bindBuffer(p.context.device, set, orderBinding, storage, p.order, 0, p.count * sizeof(uint32_t) * 2);
}

void ParticleBatch::draw(VkCommandBuffer cmd) const {
    if (state->sorted)
        vkCmdDrawIndirect(cmd, state->args.buffer, 0, 1, sizeof(VkDrawIndirectCommand));
}

ParticleSnapshot ParticleBatch::readback() const {
    auto& p = *state;
    if (!p.sorted)
        throw std::logic_error("Run the particle batch before diagnostic readback");
    ParticleSnapshot result;
    result.pool.resize(p.count);
    result.order.resize(p.count);
    if (p.interacting)
        result.events.resize(p.moving ? 2 * p.count : p.count);
    const auto keys = result.order.size() * sizeof(result.order.front());
    const auto hits = result.events.size() * sizeof(result.events.front());
    const auto orderOffset = size_t(p.slots.size);
    const auto argsOffset = orderOffset + keys;
    const auto eventsOffset = argsOffset + sizeof(result.arguments);
    Buffer staging(p.context, eventsOffset + hits, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const auto cmd = p.context.begin();
    visible(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    copy(cmd, p.slots, staging, orderOffset);
    copy(cmd, p.order, staging, keys, orderOffset);
    copy(cmd, p.args, staging, sizeof(result.arguments), argsOffset);
    if (hits)
        copy(cmd, p.events, staging, hits, eventsOffset);
    visible(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    p.context.submit();
    p.context.wait();
    staging.read(result.pool.data(), orderOffset);
    staging.read(result.order.data(), keys, orderOffset);
    staging.read(&result.arguments, sizeof(result.arguments), argsOffset);
    if (hits)
        staging.read(result.events.data(), hits, eventsOffset);
    return result;
}
} // namespace engine::gpu::vk
