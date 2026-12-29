// SPDX-License-Identifier: MIT
#include "ray-shadow-pass.hpp"
#include "ray-device.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;

void publish(VkCommandBuffer cmd, bool final) {
    VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    if (!final)
        ready.dstAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         final ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &ready, 0, nullptr, 0, nullptr);
}
} // namespace

struct RayShadowPass::State {
    Context& context;
    RayScene scene;
    std::vector<uint8_t> solidHosts;
    Buffer constants, work;
    SetLayout bindings;
    Layout layout;
    std::array<Program, 4> kernels;
    Pool pool;
    VkDescriptorSet set{};
    VkExtent2D groups{};

    State(Context& ctx, const Config& config, const Quality& quality) : context(ctx), scene(ctx) {
#if ENGINE_VULKAN_RAY_QUERY
        for (const auto& name : quality.shaders)
            solidHosts.push_back(detail::neverDiscards(config.shaderDirectory, name) &&
                                 !detail::movesVertices(config.shaderDirectory, name));
        const auto samples = quality.sceneSamples;
        constexpr auto acceleration = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        const auto device = ctx.device;
        bindings = descriptorLayout(device, {{0, uniform, compute},
                                             {1, texture, compute},
                                             {2, storage, compute},
                                             {3, acceleration, compute},
                                             {4, storage, compute}});
        layout = pipelineLayout(device, {bindings});
        const std::array names{samples == 4 ? "ray-depth4.spv" : "ray-depth.spv", "ray-first.spv",
                               "ray-edge.spv", "ray-smooth.spv"};
        for (size_t i = 0; i < names.size(); ++i)
            kernels[i] = computePipeline(device, layout, shader(device, config.shaderDirectory / names[i]));
        pool = descriptorPool(device, 1, {{uniform, 1}, {texture, 1}, {storage, 2}, {acceleration, 1}});
        set = allocate(device, pool, bindings);
        constants = Buffer(ctx, sizeof(detail::RayFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        bindBuffer(device, set, 0, uniform, constants);
#else
        (void)config;
        (void)quality;
        throw std::logic_error("Vulkan ray-query headers unavailable");
#endif
    }
};

RayShadowPass::RayShadowPass(Context& ctx, const Config& config, const Quality& q, bool hardware, bool thin) {
    if (!hardware)
        fallback = "Vulkan ray queries and acceleration structures are unavailable";
    else if (!q.shadowPages)
        fallback = "Rays need shadow pages. Set Quality::sunCascades or Quality::shadowPages";
    else if (q.directionalRefinement || q.differentialMotion || q.jointFiltering || q.sampleCutouts || thin)
        fallback = "Vulkan ray shadows need centre pages without differential motion, joint filtering, "
                   "per-sample cutouts or thin features";
    else
        state = std::make_unique<State>(ctx, config, q);
}
RayShadowPass::~RayShadowPass() = default;

bool RayShadowPass::ready() const noexcept {
    return state && !state->scene.resting();
}

VkDeviceSize RayShadowPass::prepare(const Geometry& geometry, std::span<const render::Instance> instances,
                                    const RayInputs& inputs, const Effects& effects, detail::Constants& frame,
                                    VkExtent2D extent, bool reverse, std::span<const uint32_t> lights,
                                    std::span<const uint32_t> pages, unsigned first) {
    last = {};
    prepared = false;
    if (!effects.rayShadows.enabled)
        return 0;
    last.reason = fallback;
    if (!state)
        return 0;
    const auto shown = detail::raysShown(effects, frame, pages);
    last.reason = "This view has no shadow that rays could draw";
    if (!shown.any())
        return 0;
    auto& p = *state;
    const auto [width, height] = extent;
    const auto limit = p.context.properties.limits.maxStorageBufferRange;
    // The second shade word holds intermediate edge data even with only
    // the sun. Work keeps two words of samples and one of depth per pixel.
    const auto required = first + detail::contactBytes(width, height, true);
    const auto bytes = VkDeviceSize(width) * height * 3 * sizeof(uint32_t);
    if (required > limit || bytes > limit) {
        last.reason = "Ray shadow buffers exceed Vulkan maxStorageBufferRange";
        return 0;
    }
    if (lights.size_bytes() > first)
        throw std::logic_error("Vulkan ray shadows overlap the light list");
    const auto casting = p.scene.prepare(geometry, instances, inputs, p.solidHosts, effects);
    prepared = true;
    if (!casting.ready) {
        last.reason = casting.reason.empty() ? "The trees of the scene are being built" : casting.reason;
        return 0;
    }
    if (bytes > p.work.size) {
        try {
            p.work = Buffer(p.context, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::Placement::local);
        } catch (const OutOfMemory&) {
            last.reason = "Not enough Vulkan memory for ray shadow samples";
            return 0;
        }
    }
    unsigned count{};
    const auto ray = detail::rayView(frame, effects, shown, lights, pages, width, height, reverse, first / 4,
                                     casting.mapped, count);
    if (!shown.sun && !count)
        return 0;
    p.constants.write(&ray, sizeof(ray));
    p.groups = {(width + 7) / 8, (height + 7) / 8};
    last = {.drawn = true, .lamps = count};
    return required;
}

void RayShadowPass::bind(const Image& depth, const Buffer& lights) {
    auto& p = *state;
    const auto d = p.context.device;
    bindTexture(d, p.set, 1, depth.view);
    bindBuffer(d, p.set, 2, storage, p.work);
    p.scene.bind(p.set);
    bindBuffer(d, p.set, 4, storage, lights);
}

bool RayShadowPass::pending() const noexcept {
    return prepared && (last.drawn || state->scene.pending());
}
void RayShadowPass::build(VkCommandBuffer cmd) const {
    state->scene.encode(cmd);
}

void RayShadowPass::encode(VkCommandBuffer cmd) const {
    const auto& p = *state;
    for (size_t i = 0; i < p.kernels.size(); ++i) {
        dispatch(cmd, p.layout, p.kernels[i], p.set, p.groups.width, p.groups.height);
        publish(cmd, i + 1 == p.kernels.size());
    }
}

void RayShadowPass::submitted() noexcept {
    if (prepared) {
        state->scene.submitted();
        prepared = false;
        if (last.drawn) {
            last.triangles = state->scene.triangles();
            last.bytes = state->scene.bytes();
        }
    }
}

void RayShadowPass::edited() noexcept {
    if (state)
        state->scene.edited();
    prepared = false;
}
} // namespace engine::gpu::vk
