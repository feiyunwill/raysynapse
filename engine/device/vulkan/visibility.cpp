// SPDX-License-Identifier: MIT
#include "visibility.hpp"
#include "../transport.hpp"
#include <algorithm>
#include <bit>

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto input = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
constexpr auto vertex = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
constexpr auto indirect = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
constexpr auto constants = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
void barrier(VkCommandBuffer cmd, VkPipelineStageFlags dst = stage,
             VkAccessFlags access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = access;
    vkCmdPipelineBarrier(cmd, stage, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
}
struct Kernel {
    SetLayout bindings;
    Layout layout;
    Program program;
    void create(const Context& ctx, const Config& cfg, const char* name, std::initializer_list<Slot> slots) {
        const auto device = ctx.device;
        bindings = descriptorLayout(device, slots);
        layout = pipelineLayout(device, {bindings});
        program = computePipeline(ctx, layout,
                                  shader(device, cfg.shaderDirectory / (std::string(name) + ".spv")));
    }
};
} // namespace

struct Visibility::State {
    Context& context;
    Kernel first, reduce, test, starts, draws;
    Buffer extent, frame, levels, groups;
    Buffer farthest, boxes, commands, bits, prefixes, expected, objects, args;
    Pool pool;
    std::array<VkDescriptorSet, pyramid::MIPS> mips{};
    VkDescriptorSet testSet{}, prefixSet{}, drawSet{};
    pyramid::Pyramid size;
    struct Eye {
        std::vector<unsigned> seen;
        std::array<unsigned, hidden::COUNTS> counts{};
    };
    std::array<Eye, maxTargets + 1> eyes{};
    unsigned view{}, words{}, tested{};
    bool pending = false;
    std::vector<unsigned> guess;

    State(Context& ctx, const Config& cfg, VkSampleCountFlagBits samples)
        : context(ctx), extent(ctx, sizeof(pyramid::Constants), constants),
          frame(ctx, sizeof(hidden::Constants), constants),
          groups(ctx, sizeof(VkDispatchIndirectCommand), indirect) {
        const auto device = ctx.device;
        first.create(ctx, cfg, samples == VK_SAMPLE_COUNT_4_BIT ? "depth-pyramid4" : "depth-pyramid",
                     {{0, uniform, compute}, {1, storage, compute}, {2, texture, compute}});
        reduce.create(ctx, cfg, "depth-pyramid-reduce",
                      {{0, uniform, compute}, {1, storage, compute}, {3, uniform, compute}});
        test.create(
            ctx, cfg, "hidden-test",
            {{0, uniform, compute}, {1, storage, compute}, {2, storage, compute}, {4, storage, compute}});
        starts.create(ctx, cfg, "hidden-starts",
                      {{0, uniform, compute}, {3, storage, compute}, {4, storage, compute}});
        draws.create(ctx, cfg, "hidden-draws",
                     {{0, uniform, compute},
                      {3, storage, compute},
                      {5, storage, compute},
                      {6, storage, compute},
                      {7, storage, compute}});
        constexpr unsigned n = pyramid::MIPS;
        pool = descriptorPool(device, n + 3, {{uniform, 2 * n + 3}, {storage, n + 9}, {texture, 1}});
        testSet = allocate(device, pool, test.bindings);
        prefixSet = allocate(device, pool, starts.bindings);
        drawSet = allocate(device, pool, draws.bindings);
        const auto stride = std::max(VkDeviceSize(16), ctx.properties.limits.minUniformBufferOffsetAlignment);
        levels = Buffer(ctx, stride * (n - 1), constants);
        for (unsigned i = 0; i < n; ++i) {
            mips[i] = allocate(device, pool, i ? reduce.bindings : first.bindings);
            bindBuffer(device, mips[i], 0, uniform, extent);
            if (i) {
                const glm::uvec4 from(i - 1, 0, 0, 0);
                levels.write(&from, sizeof(from), (i - 1) * stride);
                bindBuffer(device, mips[i], 3, uniform, levels, (i - 1) * stride, sizeof(from));
            }
        }
        for (const auto set : {testSet, prefixSet, drawSet})
            bindBuffer(device, set, 0, uniform, frame);
    }
    void grow(Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage, bool local = false) {
        if (b.size >= bytes)
            return;
        const auto limit = context.properties.limits.maxStorageBufferRange;
        detail::requireBuffer(bytes, limit, "Vulkan occlusion culling");
        const auto wanted = std::bit_ceil(bytes);
        b = Buffer(context, wanted <= limit && wanted <= bytes + bytes / 2 ? wanted : bytes, usage,
                   local ? Buffer::Placement::local : Buffer::Placement::mapped);
    }
    void collect() {
        // Never wait on a visibility statistic. The device's normal frame
        // fence protects the same allocation on the next prepare().
        if (!pending || !context.finished())
            return;
        auto& eye = eyes.at(view);
        eye.seen.resize(words);
        bits.read(eye.seen.data(), 4 * words, 4 * hidden::SHOWS * words);
        bits.read(eye.counts.data(), sizeof(eye.counts), 4 * hidden::PARTS * words);
        pending = false;
    }
};

Visibility::Visibility(Context& ctx, const Config& cfg, VkSampleCountFlagBits samples)
    : state(std::make_unique<State>(ctx, cfg, samples)) {}
Visibility::~Visibility() = default;

void Visibility::prepare(hidden::Plan& plan, unsigned view, const glm::mat4& vp, VkExtent2D viewport,
                         bool reverse, const Image& depth) {
    auto& p = *state;
    p.collect();
    if (p.pending)
        throw std::logic_error("Visibility lists are still in flight");
    p.view = view;
    p.tested = unsigned(plan.boxes.size());
    p.words = plan.words();
    plan.expect(p.eyes.at(view).seen, p.guess);
    p.size = pyramid::Pyramid({viewport.width, viewport.height});
    const glm::vec4 screen{float(viewport.width), float(viewport.height), reverse ? 1.f : 0.f, 0};
    const pyramid::Constants extent{screen, p.size.mips};
    const hidden::Constants data{vp, screen, {p.tested, p.words, 0, 0}, p.size.mips};
    p.frame.write(&data, sizeof(data));
    p.extent.write(&extent, sizeof(extent));
    p.grow(p.farthest, 4ull * p.size.texels, input, true);
    p.grow(p.boxes, p.tested * sizeof(hidden::Box), input);
    p.grow(p.bits, 4 * p.guess.size(), input);
    p.grow(p.prefixes, 16ull * p.words, input, true);
    p.grow(p.expected, 4ull * plan.places(), vertex);
    p.grow(p.commands, sizeof(hidden::Command) * plan.calls(), input);
    p.grow(p.objects, 4ull * plan.places(), input | vertex, true);
    p.grow(p.args, sizeof(VkDrawIndexedIndirectCommand) * plan.calls(), input | indirect, true);
    p.boxes.write(plan.boxes.data(), p.tested * sizeof(hidden::Box));
    p.bits.write(p.guess.data(), 4 * p.guess.size());
    const auto d = p.context.device;
    bindTexture(d, p.mips[0], 2, depth.view);
    for (unsigned i = 0; i < p.size.levels; ++i)
        bindBuffer(d, p.mips[i], 1, storage, p.farthest);
    bindBuffer(d, p.testSet, 1, storage, p.boxes);
    bindBuffer(d, p.testSet, 2, storage, p.farthest);
    bindBuffer(d, p.testSet, 4, storage, p.bits);
    bindBuffer(d, p.prefixSet, 3, storage, p.prefixes);
    bindBuffer(d, p.prefixSet, 4, storage, p.bits);
    bindBuffer(d, p.drawSet, 3, storage, p.prefixes);
    bindBuffer(d, p.drawSet, 5, storage, p.commands);
    bindBuffer(d, p.drawSet, 6, storage, p.objects);
    bindBuffer(d, p.drawSet, 7, storage, p.args);
}

void Visibility::draw(VkCommandBuffer cmd, hidden::Plan& plan, VkBuffer numbers, unsigned id, unsigned first,
                      unsigned count, unsigned copies) {
    auto& p = *state;
    const auto call = plan.ask(id, copies, first, count);
    using Way = hidden::Plan::Way;
    if (call.way == Way::nothing)
        return;
    const auto buffer = call.way == Way::direct   ? numbers
                        : call.way == Way::listed ? p.expected.buffer
                                                  : p.objects.buffer;
    const VkDeviceSize offset = call.region * sizeof(unsigned);
    p.context.bindVertex(cmd, 1, buffer, offset, sizeof(uint32_t));
    if (call.way == Way::counted) {
        // The shared grouped shader leaves firstInstance zero. The bound
        // region selects the compacted list even on devices without drawIndirectFirstInstance.
        constexpr auto stride = sizeof(VkDrawIndexedIndirectCommand);
        vkCmdDrawIndexedIndirect(cmd, p.args.buffer, call.command * stride, 1, stride);
    } else {
        const bool direct = call.way == Way::direct;
        vkCmdDrawIndexed(cmd, count, direct ? copies : call.copies, first, 0, direct ? id : 0);
    }
}

void Visibility::encode(VkCommandBuffer cmd) {
    auto& p = *state;
    for (unsigned i = 0; i < p.size.levels; ++i) {
        const auto mip = p.size.mips[i];
        const auto& kernel = i ? p.reduce : p.first;
        dispatch(cmd, kernel.layout, kernel.program, p.mips[i], (mip.y + 7) / 8, (mip.z + 7) / 8);
        barrier(cmd);
    }
    dispatch(cmd, p.test.layout, p.test.program, p.testSet, (p.tested + 63) / 64, 1);
    barrier(cmd);
    dispatch(cmd, p.starts.layout, p.starts.program, p.prefixSet, (p.words + 63) / 64, 1);
    barrier(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.draws.program);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.draws.layout, 0, 1, &p.drawSet, 0,
                            nullptr);
    vkCmdDispatchIndirect(cmd, p.groups.buffer, 0);
    barrier(cmd,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                VK_ACCESS_HOST_READ_BIT);
}

void Visibility::close(const hidden::Plan& plan) {
    // All mapped writes finish before vkQueueSubmit. The draw list is known
    // only after material runs have been recorded, so dispatch it indirectly.
    auto& p = *state;
    const VkDispatchIndirectCommand groups{unsigned(plan.commands.size()), 1, 1};
    p.groups.write(&groups, sizeof(groups));
    if (!plan.commands.empty())
        p.commands.write(plan.commands.data(), plan.commands.size() * sizeof(hidden::Command));
    if (!plan.list.empty())
        p.expected.write(plan.list.data(), plan.list.size() * sizeof(unsigned));
}
void Visibility::submitted() {
    state->pending = true;
}
std::span<const unsigned> Visibility::counts(unsigned view) {
    state->collect();
    return state->eyes.at(view).counts;
}
uint64_t Visibility::bytes() const noexcept {
    const auto& p = *state;
    uint64_t sum = 0;
    for (const auto* b : {&p.extent, &p.frame, &p.levels, &p.groups, &p.farthest, &p.boxes, &p.commands,
                          &p.bits, &p.prefixes, &p.expected, &p.objects, &p.args})
        sum += b->size;
    return sum;
}
} // namespace engine::gpu::vk
