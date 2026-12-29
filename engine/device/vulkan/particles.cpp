// SPDX-License-Identifier: MIT
#include "particles.hpp"
#include "graphics.hpp"

#include <algorithm>
#include <limits>

namespace engine::gpu::vk {
namespace {
constexpr unsigned maxSteps = 8, digits = 8;
constexpr std::array kernels{"particleStep",   "particleKeys",    "particleHistogram",
                             "particlePrefix", "particleScatter", "particleIndirect"};
static_assert(unsigned(particle::Kernel::indirect) + 1 == kernels.size());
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

void validate(std::span<const particle::Particle> records, unsigned roots) {
    if (records.size() > roots)
        throw std::invalid_argument("Too many particle records");
    for (const auto& p : records) {
        for (const auto& v : {p.positionAge, p.velocityLife, p.priorSize, p.style})
            for (float x : v)
                if (!std::isfinite(x))
                    throw std::invalid_argument("Nonfinite particle record");
        if (p.positionAge[3] >= 0 &&
            (p.positionAge[3] >= p.velocityLife[3] || p.priorSize[3] < (std::numeric_limits<float>::min)()))
            throw std::invalid_argument("Check particle age, lifetime and radius");
    }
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
    std::array<Program, kernels.size()> programs;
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
        if (spacing > UINT32_MAX / (maxSteps + digits - 1))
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
        const auto load = [&](const char* entry) {
            return computePipeline(device, layout, shader(device, directory / (std::string(entry) + ".spv")));
        };
        for (size_t i = 0; i < kernels.size(); ++i)
            programs[i] = load(kernels[i]);
        if (interactions)
            contact = load("particleInteract");
        descriptors = descriptorPool(device, 1, {{dynamic, 1}, {storage, stores}});
        set = allocate(device, descriptors, bindings);
        slots = Buffer(ctx, sizes.particleBytes, writable, Buffer::Placement::local);
        order = Buffer(ctx, sizes.keyBytes, writable, Buffer::Placement::local);
        args = Buffer(ctx, sizeof(VkDrawIndirectCommand), writable | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                      Buffer::Placement::local);
        constants = Buffer(ctx, stride * (maxSteps + digits - 1),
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
        if (input.steps > maxSteps || clock + input.steps > (1u << 22) || input.seed > 0xffffff ||
            !std::isfinite(input.rate) || input.rate < 0 || !std::isfinite(input.nearDepth) ||
            input.nearDepth < 0 || !std::isfinite(input.farDepth) ||
            (input.farDepth != 0 && input.farDepth <= input.nearDepth) || !input.vertices ||
            input.vertices > 0xffffff)
            throw std::invalid_argument("Check particle clock, seed, rate, depth and vertex count");
        particle::Frame result{};
        particle::setSource(result, input.source);
        if (!std::isnormal(input.source.centreRadius[3]) || !std::isnormal(input.source.spreadLifetime[3]))
            throw std::invalid_argument("Particle radius and lifetime must be normal floats");
        particle::setMotion(result, input.motion);
        unsigned flags = particle::wind;
        if (interacting) {
            result.reserved[0] = plan.shape;
            result.reserved[1] = {plan.friction, float(input.floorContact), float(plan.nodes), 0};
        } else if (input.floorContact)
            flags |= particle::floorContact;
        if (input.flow) {
            const auto& flow = *input.flow;
            if (!flow.buffer || !flow.buffer->storageOn(context) || !std::isnormal(flow.spacing) ||
                flow.spacing <= 0)
                throw std::invalid_argument(
                    "Particle flow requires a storage buffer on this device and positive spacing");
            const auto& buffer = *flow.buffer;
            if (buffer.buffer == slots.buffer || buffer.buffer == order.buffer ||
                buffer.buffer == args.buffer || buffer.buffer == events.buffer ||
                buffer.buffer == rules.buffer || buffer.buffer == constants.buffer)
                throw std::invalid_argument("Particle flow cannot alias batch buffers");
            auto cells =
                (std::min)(buffer.size, VkDeviceSize(context.properties.limits.maxStorageBufferRange)) /
                sizeof(particle::Vec4);
            for (unsigned i = 0; i < 3; ++i) {
                const auto n = flow.grid[i];
                if (n < 2 || n > 0xffffff || n > cells || !std::isfinite(flow.origin[i]))
                    throw std::invalid_argument("Check particle flow dimensions and storage");
                cells /= n;
                result.grid[i] = float(n);
                result.origin[i] = flow.origin[i];
            }
            result.grid[3] = flow.spacing;
            flags |= particle::flow;
        }
        particle::configure(result, count, input.active.value_or(count), flags);
        result.origin[3] = delta;
        result.control[1] = input.rate;
        result.control[3] = float(input.seed);
        const auto& f = input.forward;
        const auto length = std::hypot(double(f[0]), double(f[1]), double(f[2]));
        if (!std::isfinite(length) || length == 0)
            throw std::invalid_argument("Invalid particle view");
        double offset = 0;
        for (unsigned i = 0; i < 3; ++i) {
            result.view[i] = float(f[i] / length);
            offset += double(result.view[i]) * input.eye[i];
        }
        if (!std::isfinite(offset) || std::abs(offset) > (std::numeric_limits<float>::max)())
            throw std::invalid_argument("Invalid particle eye position");
        result.view[3] = float(offset);
        result.stage = {0, input.nearDepth, input.farDepth, float(input.vertices)};
        return result;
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
    validate(records, roots());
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
    if (!p.count || !(p.clock + input.steps))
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
    // Each simulation step gets a distinct snapshot. Digit zero reuses the
    // final step's constants. The other seven digits change only stage.x.
    unsigned previous = 0;
    const auto issue = [&](particle::Dispatch op) {
        if (previous)
            visible(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        const auto step = (std::min)(previous + 1, input.steps);
        const uint32_t offset = ((step ? step - 1 : 0) + op.digit) * p.stride;
        params.control[0] = float(p.clock + step) * p.delta;
        params.reserved[1][3] = p.moving ? (p.pending && step == 1 ? 2.f : 1.f) : 0.f;
        params.stage[0] = float(op.digit);
        if (op.pass == particle::Kernel::step || op.pass == particle::Kernel::keys ||
            (op.pass == particle::Kernel::histogram && op.digit))
            p.constants.write(&params, sizeof(params), offset);
        const auto& program =
            p.interacting && op.pass == particle::Kernel::step ? p.contact : p.programs[unsigned(op.pass)];
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set, 1, &offset);
        vkCmdDispatch(cmd, op.groups, 1, 1);
        ++previous;
    };
    for (unsigned i = 1; i < input.steps; ++i)
        particle::schedule(p.count, true, false, issue);
    particle::schedule(p.count, input.steps != 0, true, issue);
    visible(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    p.context.submit();
    p.clock += input.steps;
    if (input.steps)
        p.pending = false;
    p.sorted = true;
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
