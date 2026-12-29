// SPDX-License-Identifier: MIT
#include "field.hpp"
#include "layer-upload.hpp"

#include <algorithm>
#include <stdexcept>

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto dynamic = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto record = sizeof(glm::vec4);

Image resolveTexture(Context& ctx, const ResolveTexture& src) {
    if (!src.layers.empty()) {
        std::vector<const render::Texture*> maps;
        for (const auto& layer : src.layers)
            maps.push_back(&layer);
        return layers::upload(ctx, support(ctx), maps, unsigned(maps.size()), "Vulkan custom resolve");
    }
    const VkExtent2D extent{src.width, src.height};
    return src.rgba16f.empty() ? uploadedImage(ctx, extent, 1, output, std::as_bytes(src.rgba8))
                               : uploadedImage(ctx, extent, 1, hdr, std::as_bytes(src.rgba16f));
}

Sampler resolveSampler(Context& ctx, ResolveSampler mode) {
    if (mode == ResolveSampler::nearestClamp) {
        VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        info.minFilter = info.magFilter = VK_FILTER_NEAREST;
        info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        info.maxLod = VK_LOD_CLAMP_NONE;
        return Sampler::make(ctx.device, "Create Vulkan nearest resolve sampler", vkCreateSampler, &info);
    }
    const bool aniso = mode == ResolveSampler::anisotropicRepeat && ctx.features.samplerAnisotropy;
    return sampler(ctx.device,
                   mode == ResolveSampler::linearClamp ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
                                                       : VK_SAMPLER_ADDRESS_MODE_REPEAT,
                   aniso ? std::min(8.f, ctx.properties.limits.maxSamplerAnisotropy) : 1.f);
}

// State can be zeroed by transfer, stepped by compute, read by the next
// dispatch or copied and shaded. Consecutive graph kernels may alias.
void orderState(VkCommandBuffer cmd) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    constexpr auto writers = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cmd, writers, writers | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &memory, 0,
                         nullptr, 0, nullptr);
}
} // namespace

struct HostResolve::Simulation {
    struct Step {
        detail::FieldDispatch dispatch;
        std::array<std::byte, 256 - sizeof(detail::FieldDispatch)> padding{};
    };
    static_assert(sizeof(Step) == 256);
    struct Snapshot {
        Buffer staging;
        FieldCopy ticket{};
        bool complete = false;
    };
    const FieldProgram definition;
    Buffer inputs, parameters;
    std::array<Buffer, 2> states;
    SetLayout bindings;
    Layout layout;
    Pool pool;
    std::array<VkDescriptorSet, 2> sets{};
    Program update;
    std::array<Snapshot, FieldCopy::slots> copies;
    std::array<Step, FieldFrame::maxSteps> steps{};
    unsigned read = 0, start{}, next{}, count{};
    bool initialized = false, reset{};
    Snapshot* planned{};
    FieldCopy request{};

    Simulation(Context& ctx, const Config& config, FieldProgram program) : definition(program) {
        const auto d = ctx.device;
        const auto& limits = ctx.properties.limits;
        const auto buffers = program.graph ? 1u : 2u;
        if (std::max(program.inputs, program.states) > limits.maxStorageBufferRange / record ||
            sizeof(Step) % limits.minUniformBufferOffsetAlignment ||
            !limits.maxDescriptorSetUniformBuffersDynamic ||
            limits.maxPerStageDescriptorStorageBuffers < buffers + 1 ||
            limits.maxComputeWorkGroupInvocations < 64 || limits.maxComputeWorkGroupSize[0] < 64 ||
            (FieldProgram::maxRecords + 63) / 64 > limits.maxComputeWorkGroupCount[0])
            throw std::invalid_argument("Field exceeds Vulkan compute or buffer limits");
        inputs = Buffer(ctx, program.inputs * record, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        parameters = Buffer(ctx, sizeof(steps), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        for (unsigned i = 0; i < buffers; ++i)
            states[i] = Buffer(ctx, program.states * record,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               Buffer::Placement::local);
        const Slot slots[]{
            {0, dynamic, compute}, {1, storage, compute}, {2, storage, compute}, {3, storage, compute}};
        bindings = descriptorLayout(d, std::span(slots).first(2 + buffers));
        layout = pipelineLayout(d, {bindings});
        pool = descriptorPool(d, buffers, {{dynamic, buffers}, {storage, buffers * (buffers + 1)}});
        for (unsigned i = 0; i < buffers; ++i) {
            const auto group = sets[i] = allocate(d, pool, bindings);
            bindBuffer(d, group, 0, dynamic, parameters, 0,
                       program.graph ? sizeof(detail::FieldDispatch) : sizeof(detail::FieldDispatch::words));
            bindBuffer(d, group, 1, storage, inputs);
            bindBuffer(d, group, 2, storage, states[i]);
            if (!program.graph)
                bindBuffer(d, group, 3, storage, states[1 - i]);
        }
        const auto kernel =
            shader(d, config.shaderDirectory / (program.graph ? "field-graph.spv" : "field-step.spv"));
        update = computePipeline(ctx, layout, kernel);
    }

    Snapshot* available(Context& ctx, FieldCopy copy) {
        Snapshot* free = nullptr;
        for (auto& item : copies) {
            // prepare follows the previous submission fence. Later frames
            // must not delay polling an already completed copy.
            if (item.ticket.tag) {
                item.complete = true;
                if (item.ticket.tag == copy.tag)
                    throw std::invalid_argument("Field copy tag already in use");
            } else if (!free)
                free = &item;
        }
        if (!copy.tag)
            return nullptr;
        if (!free)
            throw std::invalid_argument("Poll a field copy before requesting another");
        if (free->staging.size < copy.count * record)
            free->staging = Buffer(ctx, copy.count * record, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        return free;
    }

    void prepare(Context& ctx, const FieldFrame& frame) {
        const auto schedule = detail::fieldSchedule(definition, frame);
        planned = available(ctx, frame.copy);
        request = frame.copy;
        reset = frame.reset || !initialized;
        start = reset ? 0u : read;
        count = frame.inputs.empty() ? 0 : definition.graph ? unsigned(schedule.size()) : frame.steps;
        next = definition.graph ? 0 : start ^ (count & 1);
        if (!frame.inputs.empty())
            inputs.write(frame.inputs.data(), frame.inputs.size_bytes());
        for (unsigned i = 0; i < count; ++i) {
            if (definition.graph)
                steps[i].dispatch = schedule[i];
            else
                steps[i].dispatch.words = {definition.inputs, definition.states, i, count};
        }
        if (count)
            parameters.write(steps.data(), count * sizeof(Step));
    }

    void encode(VkCommandBuffer cmd) const {
        // All changes are recorded into this submission. Dropping it must
        // preserve the last committed read buffer, arena and snapshot tags.
        if (reset) {
            for (const auto& state : states)
                if (state.buffer)
                    vkCmdFillBuffer(cmd, state.buffer, 0, VK_WHOLE_SIZE, 0);
        }
        orderState(cmd);
        if (count)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, update);
        unsigned source = start;
        for (unsigned i = 0; i < count; ++i) {
            const auto offset = uint32_t(i * sizeof(Step));
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[source], 1,
                                    &offset);
            const auto lanes = definition.graph ? steps[i].dispatch.words[3] : definition.states;
            vkCmdDispatch(cmd, (lanes + 63) / 64, 1, 1);
            orderState(cmd);
            if (!definition.graph)
                source ^= 1;
        }
        if (planned) {
            const VkBufferCopy region{request.first * record, 0, request.count * record};
            vkCmdCopyBuffer(cmd, states[next].buffer, planned->staging.buffer, 1, &region);
            VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            visible.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            visible.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                 &visible, 0, nullptr, 0, nullptr);
        }
    }

    void submitted() {
        initialized = true;
        read = next;
        if (planned) {
            planned->ticket = request;
            planned->complete = false;
            planned = nullptr;
        }
    }
};

HostResolve::HostResolve(Context& ctx, const Config& config, const Quality& quality) : context(ctx) {
    const auto d = ctx.device;
    const auto& limits = ctx.properties.limits;
    const auto* custom = quality.resolve;
    if (quality.field.enabled())
        field = std::make_unique<Simulation>(ctx, config, quality.field);
    if (bool(field) == bool(custom))
        throw std::invalid_argument("Configure either a Vulkan field or a custom resolve");

    constexpr unsigned firstMap = 5, firstSampler = 20;
    std::vector<Slot> slots{{0, uniform, fragment},
                            {1, texture, fragment},
                            {2, texture, fragment},
                            {3, texture, fragment},
                            {4, filter, fragment}};
    samplers.push_back(resolveSampler(ctx, ResolveSampler::linearClamp));
    if (custom) {
        const auto images = uint32_t(3 + custom->textures.size());
        const auto filters = uint32_t(1 + custom->samplers.size());
        if (images > limits.maxPerStageDescriptorSampledImages ||
            images > limits.maxDescriptorSetSampledImages || filters > limits.maxPerStageDescriptorSamplers ||
            filters > limits.maxDescriptorSetSamplers)
            throw std::invalid_argument("Custom resolve exceeds Vulkan image or sampler limits");
        for (unsigned i = 0; i < custom->textures.size(); ++i) {
            slots.push_back({firstMap + i, texture, fragment});
            textures.push_back(resolveTexture(ctx, custom->textures[i]));
        }
        for (unsigned i = 0; i < custom->samplers.size(); ++i) {
            slots.push_back({firstSampler + i, filter, fragment});
            samplers.push_back(resolveSampler(ctx, custom->samplers[i]));
        }
        pool = descriptorPool(d, 1, {{uniform, 1}, {texture, images}, {filter, filters}});
    } else {
        slots.push_back({5, storage, fragment});
        slots.push_back({6, storage, fragment});
        pool = descriptorPool(d, 1, {{uniform, 1}, {texture, 3}, {filter, 1}, {storage, 2}});
    }
    bindings = descriptorLayout(d, slots);
    layout = pipelineLayout(d, {bindings});
    set = allocate(d, pool, bindings);
    constants = Buffer(ctx, sizeof(detail::Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    bindBuffer(d, set, 0, uniform, constants);
    bindSampler(d, set, 4, samplers.front());
    if (field)
        bindBuffer(d, set, 5, storage, field->inputs);
    for (unsigned i = 0; i < textures.size(); ++i)
        bindTexture(d, set, firstMap + i, textures[i].view);
    for (unsigned i = 1; i < samplers.size(); ++i)
        bindSampler(d, set, firstSampler + i - 1, samplers[i]);

    const auto target = colorPass(d, VK_FORMAT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output, true,
                                  VK_SAMPLE_COUNT_1_BIT, !ctx.features.independentBlend, false, false, false,
                                  {.reused = true});
    const auto vs = shader(d, config.shaderDirectory / "resolve-vs.spv");
    const auto name = std::string(field ? "field-resolve" : "custom-resolve") +
                      (quality.sceneSamples == 4 ? "4-ps.spv" : "-ps.spv");
    const auto ps = shader(d, config.shaderDirectory / name);
    program = graphics(ctx, {.pass = target,
                           .layout = layout,
                           .vs = vs,
                           .ps = ps,
                           .mesh = false,
                           .twoSided = true,
                           .depth = false,
                           .dual = true});
}

HostResolve::~HostResolve() = default;

bool HostResolve::prepare(const detail::Constants& frame, glm::vec3 ambient, const ResolveFrame& custom,
                          const FieldFrame& request, VkImageView color, VkImageView motion,
                          VkImageView history) {
    if (!field && !custom.enabled)
        return false;
    const auto d = context.device;
    if (field) {
        field->prepare(context, request);
        bindBuffer(d, set, 6, storage, field->states[field->next]);
    }
    const auto copy = field ? detail::fieldResolve(frame, request, field->definition, ambient)
                            : detail::customResolve(frame, custom, ambient);
    constants.write(&copy, sizeof(copy));
    bindTexture(d, set, 1, color);
    bindTexture(d, set, 2, motion);
    bindTexture(d, set, 3, history);
    return true;
}

void HostResolve::encode(VkCommandBuffer cmd) {
    if (field)
        field->encode(cmd);
}

void HostResolve::draw(VkCommandBuffer cmd) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, program);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void HostResolve::submitted() {
    if (field)
        field->submitted();
}

bool HostResolve::poll(uint64_t tag, std::span<glm::vec4> destination) {
    if (field && tag)
        for (auto& item : field->copies) {
            if (item.ticket.tag != tag)
                continue;
            if (item.ticket.count != destination.size())
                throw std::invalid_argument("Wrong field copy destination length");
            if (!item.complete && !context.finished())
                return false;
            item.staging.read(destination.data(), destination.size_bytes());
            item.ticket = {};
            return true;
        }
    throw std::invalid_argument("Unknown field copy tag");
}
} // namespace engine::gpu::vk
