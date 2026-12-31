// SPDX-License-Identifier: MIT
#include "../passes/reflection.hpp"
#include "reflection.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto target = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

View mip(VkDevice device, const Image& image, unsigned index) {
    VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    info.image = image.image;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info.format = image.format;
    info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, index, 1, 0, 1};
    return View::make(device, "Create Vulkan reflection mip", vkCreateImageView, &info);
}

void transition(VkCommandBuffer cmd, const Image& color, const Image& depth, VkImageLayout before,
                VkImageLayout after, unsigned base, unsigned count) {
    VkImageMemoryBarrier barriers[2]{};
    auto& b = barriers[0];
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.srcAccessMask = before == VK_IMAGE_LAYOUT_GENERAL ? VK_ACCESS_SHADER_WRITE_BIT : 0;
    b.dstAccessMask =
        after == VK_IMAGE_LAYOUT_GENERAL ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = before;
    b.newLayout = after;
    b.image = color.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base, count, 0, 1};
    barriers[1] = b;
    barriers[1].image = depth.image;
    vkCmdPipelineBarrier(cmd, stage, stage, 0, 0, nullptr, 0, nullptr, 2, barriers);
}
} // namespace

ReflectionPass::ReflectionPass(Context& ctx, const Config& config, const Quality& quality, VkSampler clamp,
                               VkImageView empty, VkDescriptorSetLayout sceneBindings,
                               std::span<const VkDescriptorSet, flights> scenes, std::span<const Slot> slots,
                               VkRenderPass renderPass, VkFormat depthType, VkImageUsageFlags usageFlags)
    : device(ctx.device), linear(clamp), blank(empty), scenePass(renderPass),
      depthFormat(depthType),
      samples(quality.sceneSamples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT),
      depthUsage(usageFlags), reversed(quality.reversedDepth),
      mirrored(quality.reflectionTechnique == ReflectionTechnique::automatic &&
               !quality.reflectionPlanes.empty()) {
    // Both captures use the camera shaders and scene bindings with their own
    // uniforms. Neither may sample the trace that will consume their outputs.
    const unsigned setsPerFlight = mirrored ? 2 : 1;
    const unsigned sets = setsPerFlight * flights;
    const auto count = unsigned(slots.size()) * sets;
    pool =
        descriptorPool(device, sets, {{uniform, sets}, {storage, count}, {texture, count}, {filter, count}});
    const auto capture = [&](unsigned flight, const Buffer& frame) {
        const auto set = allocate(device, pool, sceneBindings);
        bindBuffer(device, set, 0, uniform, frame);
        bindTexture(device, set, 14, blank);
        bindTexture(device, set, 19, blank);
        for (const auto& slot : slots) {
            if (slot.binding == 0 || slot.binding == 14 || slot.binding == 19)
                continue;
            VkCopyDescriptorSet copy{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
            copy.srcSet = scenes[flight];
            copy.dstSet = set;
            copy.srcBinding = copy.dstBinding = slot.binding;
            copy.descriptorCount = 1;
            copies[flight].push_back(copy);
        }
        return set;
    };
    for (unsigned k = 0; k < flights; ++k) {
        surfaceFrame[k] = Buffer(ctx, sizeof(detail::Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        constants[k] = Buffer(ctx, sizeof(detail::ReflectionConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        surfaceSets[k] = capture(k, surfaceFrame[k]);
        if (mirrored) {
            mirrorFrame[k] = Buffer(ctx, sizeof(detail::Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            mirrorSets[k] = capture(k, mirrorFrame[k]);
        }
    }

    pyramidBindings = descriptorLayout(device, {{0, texture, compute},
                                                {1, target, compute},
                                                {2, texture, compute},
                                                {3, target, compute},
                                                {4, storage, compute}});
    traceBindings = descriptorLayout(device, {{0, texture, compute},
                                              {1, texture, compute},
                                              {2, texture, compute},
                                              {3, texture, compute},
                                              {4, uniform, compute},
                                              {5, filter, compute},
                                              {6, target, compute},
                                              {7, texture, compute},
                                              {8, texture, compute},
                                              {9, texture, compute},
                                              {10, texture, compute},
                                              {11, storage, compute}});
    arguments = descriptorLayout(device, {{0, storage, compute}});
    pyramidLayout = pipelineLayout(device, {pyramidBindings});
    traceLayout = pipelineLayout(device, {traceBindings});
    tileLayout = pipelineLayout(device, {traceBindings, arguments});
    const auto load = [&](VkPipelineLayout layout, const char* name) {
        return computePipeline(ctx, layout, shader(device, config.shaderDirectory / name));
    };
    first = load(pyramidLayout, "reflect-first.spv");
    reduce = load(pyramidLayout, "reflect-reduce.spv");
    reset = load(tileLayout, "reflect-reset.spv");
    const bool four = samples == VK_SAMPLE_COUNT_4_BIT;
    // The FSR camera also resolves its virtual view before reducing
    // the mirror, even with no stock temporal scale selected.
    const bool resolveMirror = quality.temporalScale != TemporalScale::off ||
                               (quality.photometric && quality.upscale.has_value());
    if (mirrored && resolveMirror) {
        historyBindings = descriptorLayout(device, {{0, uniform, compute},
                                                    {1, texture, compute},
                                                    {2, texture, compute},
                                                    {3, texture, compute},
                                                    {4, target, compute}});
        historyLayout = pipelineLayout(device, {historyBindings});
        resolve = load(historyLayout, four ? "reflect-history-4.spv" : "reflect-history.spv");
    }
    const auto* fourClass = resolve ? "reflect-classify-4-history.spv" : "reflect-classify-4.spv";
    const auto* fourTrace = resolve ? "reflect-trace-4-history.spv" : "reflect-trace-4.spv";
    classify = load(tileLayout, four ? fourClass : "reflect-classify.spv");
    const auto* traceName = four ? fourTrace : "reflect-trace.spv";
    const auto wet = quality.weather ? std::string("weather-") + traceName : std::string(traceName);
    trace = load(traceLayout, wet.c_str());
}

VkDeviceSize ReflectionPass::mirrorBytes(unsigned width, unsigned height) const noexcept {
    if (!mirrored || !detail::canMirror(width, height, unsigned(samples), bool(resolve)))
        return 0;
    return detail::mirrorBytes(width, height, unsigned(samples), bool(resolve));
}

struct ReflectionPass::Camera::Pyramid {
    struct Level {
        View color, depth;
        VkDescriptorSet reduce{};
    };
    Image color, depth;
    std::vector<Level> levels;
    std::array<VkDescriptorSet, 2> first{};
    Pool pool;

    Pyramid(Context& ctx, const ReflectionPass& pass, const Buffer& tiles, VkExtent2D full,
            std::array<VkImageView, 2> input) {
        const auto d = ctx.device;
        const auto [width, height] = full;
        const auto count = detail::reflectionMipCount(width, height);
        const VkExtent2D half{(width + 1) / 2, (height + 1) / 2};
        color = Image(ctx, half, hdr, usage, VK_IMAGE_ASPECT_COLOR_BIT, count);
        depth = Image(ctx, half, hdr, usage, VK_IMAGE_ASPECT_COLOR_BIT, count);

        pool = descriptorPool(d, count + 1,
                              {{texture, 2 * (count + 1)}, {target, 2 * (count + 1)}, {storage, count + 1}});
        const auto reduction = [&](VkImageView sourceColor, VkImageView sourceDepth,
                                   const Level& outputLevel) {
            const auto set = allocate(d, pool, pass.pyramidBindings);
            bindTexture(d, set, 0, sourceColor);
            bindStorageImage(d, set, 1, outputLevel.color);
            bindTexture(d, set, 2, sourceDepth);
            bindStorageImage(d, set, 3, outputLevel.depth);
            bindBuffer(d, set, 4, storage, tiles);
            return set;
        };
        levels.resize(count);
        for (unsigned i = 0; i < count; ++i) {
            auto& next = levels[i];
            next.color = mip(d, color, i);
            next.depth = mip(d, depth, i);
            if (i)
                next.reduce = reduction(levels[i - 1].color, levels[i - 1].depth, next);
        }

        for (unsigned i = 0; i < 2; ++i)
            first[i] = reduction(input[i], input[i], levels.front());
    }
    void reduce(const ReflectionPass& pass, VkCommandBuffer cmd, unsigned index, unsigned i) const {
        if (!i)
            transition(cmd, color, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, unsigned(levels.size()));
        const auto width = (std::max)(1u, color.extent.width >> i);
        const auto height = (std::max)(1u, color.extent.height >> i);
        dispatch(cmd, pass.pyramidLayout, i ? pass.reduce : pass.first,
                 i ? levels[i].reduce : first[index], (width + 7) / 8, (height + 7) / 8);
        transition(cmd, color, depth, VK_IMAGE_LAYOUT_GENERAL, read, i, 1);
    }
};

// A reflected camera is clipped to the selected plane and has a history pair
// independent of the screen trace. Reduced tiers can use a smaller viewport.
struct ReflectionPass::Camera::VirtualView {
    Image radiance, motion, depth;
    Framebuffer frame;
    std::array<Image, 2> history;
    std::array<VkDescriptorSet, 2> resolve{};
    std::unique_ptr<Pyramid> pyramid;
    Pool pool;

    VirtualView(Context& ctx, const ReflectionPass& pass, const Buffer& tiles, glm::uvec2 size) {
        const VkExtent2D extent{size.x, size.y};
        constexpr auto attachments = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        radiance = Image(ctx, extent, hdr, attachments, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, pass.samples);
        motion = Image(ctx, extent, hdr, attachments, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, pass.samples);
        depth = Image(ctx, extent, pass.depthFormat, pass.depthUsage,
                      VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1, pass.samples);
        const auto d = ctx.device;
        frame = framebuffer(d, pass.scenePass, extent, std::array{radiance.view, motion.view, depth.view});
        std::array inputs{radiance.view, radiance.view};
        if (pass.resolve) {
            pool = descriptorPool(d, 2, {{uniform, 2}, {texture, 6}, {target, 2}});
            for (unsigned i = 0; i < 2; ++i) {
                history[i] = Image(ctx, extent, hdr, usage);
                inputs[i] = history[i].view;
                const auto set = resolve[i] = allocate(d, pool, pass.historyBindings);
                bindBuffer(d, set, 0, uniform, pass.mirrorFrame[0]);
                bindTexture(d, set, 1, radiance.view);
                bindTexture(d, set, 2, motion.view);
                bindStorageImage(d, set, 4, inputs[i]);
            }
        }
        if (pass.resolve || pass.samples == VK_SAMPLE_COUNT_1_BIT)
            pyramid = std::make_unique<Pyramid>(ctx, pass, tiles, extent, inputs);
    }
};

ReflectionPass::Camera::~Camera() = default;

ReflectionPass::Camera::Camera(Context& ctx, const ReflectionPass& pass, const Image& surface,
                               const Image& position, const std::array<Image, 2>& history,
                               bool reserveMirror) {
    const auto d = ctx.device;
    const auto [width, height] = surface.extent;
    const auto bytes = detail::reflectionTiles(width, height);
    detail::requireBuffer(bytes, ctx.properties.limits.maxStorageBufferRange, "Vulkan reflection tiles");
    tiles = Buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::Placement::local);
    arguments = Buffer(ctx, sizeof(VkDispatchIndirectCommand),
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                       Buffer::Placement::local);

    previous = std::make_unique<Pyramid>(ctx, pass, tiles, surface.extent,
                                         std::array{history[0].view, history[1].view});
    if (reserveMirror && pass.mirrorBytes(width, height))
        mirror = std::make_unique<VirtualView>(ctx, pass, tiles, detail::mirrorExtent(width, height));
    fallback = pass.resolve ? pass.blank : surface.view;
    result = Image(ctx, surface.extent, hdr, usage);
    pool = descriptorPool(d, 3, {{uniform, 2}, {filter, 2}, {texture, 16}, {target, 2}, {storage, 3}});
    request = allocate(d, pool, pass.arguments);
    bindBuffer(d, request, 0, storage, arguments);
    for (unsigned i = 0; i < 2; ++i) {
        const auto set = trace[i] = allocate(d, pool, pass.traceBindings);
        bindTexture(d, set, 0, surface.view);
        bindTexture(d, set, 1, position.view);
        bindTexture(d, set, 2, history[1 - i].view);
        bindTexture(d, set, 3, previous->color.view);
        bindBuffer(d, set, 4, uniform, pass.constants[0]);
        bindSampler(d, set, 5, pass.linear);
        bindStorageImage(d, set, 6, result.view);
        bindTexture(d, set, 7, previous->depth.view);

        bindBuffer(d, set, 11, storage, tiles);
    }
}

bool ReflectionPass::Camera::prepare(ReflectionPass& pass, const render::Perspective& camera,
                                     const Effects& effects, detail::Constants& scene, bool cut,
                                     bool accumulating, bool wet, VkExtent2D viewport, unsigned write,
                                     const detail::Mirror& plane, VkImageView history,
                                     VkDescriptorSet sceneSet, unsigned flight) {
    const glm::uvec2 size{result.extent.width, result.extent.height};
    const auto attempt = passes::reflection::prepare(accepted, detail::reflectionStrength(effects),
                                                     camera, scene.reserved[1].x, size, cut, plane);
    const bool active = attempt.active;
    pending = attempt.next;
    usable = attempt.usable;
    bindTexture(pass.device, sceneSet, 14, active ? result.view : pass.blank);
    // The single-sample motion attachment transports a moving reflected
    // solid's velocity to its receiver. The virtual view itself writes it.
    const bool carry = active && plane.moving && mirror && pass.samples == VK_SAMPLE_COUNT_1_BIT;
    bindTexture(pass.device, sceneSet, 19, carry ? mirror->motion.view : pass.blank);
    if (!active)
        return false;
    // FSR returns exposed colour and physical receiver depth in its result,
    // distinct from the ordinary ping-pong history. Rebind both consumers
    // after the camera's previous submission has retired, also on the return to stock.
    bindBuffer(pass.device, trace[write], 4, uniform, pass.constants[flight]);
    bindTexture(pass.device, trace[write], 2, history);
    const auto initial = previous->first[1 - write];
    bindTexture(pass.device, initial, 0, history);
    bindTexture(pass.device, initial, 2, history);
    auto c = attempt.constants(accepted, camera, effects.screenReflections, {viewport.width, viewport.height},
                               unsigned(previous->levels.size()), accumulating, wet);
    const bool planar = plane.index != UINT32_MAX;
    VkImageView input = fallback, color = pass.blank, depth = pass.blank;
    if (planar) {
        if (!mirror || plane.size.x > mirror->radiance.extent.width ||
            plane.size.y > mirror->radiance.extent.height)
            throw std::logic_error("Planar reflection exceeds Vulkan mirror reservation");
        const auto view = detail::mirrorConstants(scene, plane, accepted.source, cut);
        pass.mirrorFrame[flight].write(&view, sizeof(view));
        detail::mirrorTrace(c, plane, scene, effects.reflections);
        input = mirror->radiance.view;
        if (pass.resolve) {
            // Previous mirror pixels are undefined after a cut, resize or plane switch.
            bindBuffer(pass.device, mirror->resolve[write], 0, uniform, pass.mirrorFrame[flight]);
            bindTexture(pass.device, mirror->resolve[write], 3,
                        view.temporal.x > 0 ? mirror->history[1 - write].view : pass.blank);
            input = mirror->history[write].view;
        }
        if (mirror->pyramid) {
            color = mirror->pyramid->color.view;
            depth = mirror->pyramid->depth.view;
        }
    }
    bindTexture(pass.device, trace[write], 8, input);
    bindTexture(pass.device, trace[write], 9, color);
    bindTexture(pass.device, trace[write], 10, depth);
    pass.constants[flight].write(&c, sizeof(c));
    detail::enableReflections(scene, effects.screenReflections, plane.moving);
    auto front = scene;
    front.occlusion.y = -1.f;
    pass.surfaceFrame[flight].write(&front, sizeof(front));
    vkUpdateDescriptorSets(pass.device, 0, nullptr, unsigned(pass.copies[flight].size()),
                           pass.copies[flight].data());
    return true;
}

void ReflectionPass::Camera::beginMirror(const ReflectionPass& pass, VkCommandBuffer cmd,
                                         const detail::Mirror& plane) const {
    // Clear the whole reserved area. Lower quality tiers or reconstruction
    // use only its top left, but the mip reductions still span the reservation.
    beginPass(cmd, pass.scenePass, mirror->frame, mirror->radiance.extent, {}, true,
              pass.reversed ? 0.f : 1.f);
    const VkViewport viewport{0, float(plane.size.y), float(plane.size.x), -float(plane.size.y), 0, 1};
    const VkRect2D bounds{{0, 0}, {plane.size.x, plane.size.y}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &bounds);
}

void ReflectionPass::Camera::encode(const ReflectionPass& pass, VkCommandBuffer cmd, unsigned write,
                                    VkExtent2D viewport) const {
    using passes::reflection::Chain;
    const std::array sets{trace[write], request};
    const auto bindTiles = [&] {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.tileLayout, 0, 2, sets.data(), 0, nullptr);
    };
    const auto count = [](const Pyramid& chain) { return unsigned(chain.levels.size()); };
    const bool planar = pending.source.plane != UINT32_MAX;
    VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    passes::reflection::record(
        {planar && pass.resolve, planar && mirror->pyramid ? count(*mirror->pyramid) : 0, usable ? count(*previous) : 0},
        passes::reflection::Commands{
            .reset = [&] {
                storageTransition(cmd, result.image, true);
                bindTiles();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.reset);
                vkCmdDispatch(cmd, 1, 1, 1);
                vkCmdPipelineBarrier(cmd, stage, stage, 0, 1, &ready, 0, nullptr, 0, nullptr);
            },
            .resolve = [&] {
                const auto& destination = mirror->history[write];
                storageTransition(cmd, destination.image, true);
                dispatch(cmd, pass.historyLayout, pass.resolve, mirror->resolve[write],
                         (destination.extent.width + 7) / 8, (destination.extent.height + 7) / 8);
                storageTransition(cmd, destination.image, false);
            },
            .reduce = [&](Chain chain, unsigned level) {
                const bool own = chain == Chain::mirror;
                (own ? *mirror->pyramid : *previous).reduce(pass, cmd, own ? write : 1 - write, level);
            },
            .filtered = [&](Chain chain) {
                if (chain == Chain::mirror)
                    bindTiles();
            },
            .classify = [&] {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.classify);
                vkCmdDispatch(cmd, (viewport.width + 7) / 8, (viewport.height + 7) / 8, 1);
                ready.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
                vkCmdPipelineBarrier(cmd, stage, stage | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &ready, 0, nullptr, 0,
                                     nullptr);
            },
            .trace = [&] {
                // Classification rejects every ray on a cut. The indirect dispatch
                // still needs its statically referenced descriptors in sampled layouts.
                if (!usable)
                    transition(cmd, previous->color, previous->depth, VK_IMAGE_LAYOUT_UNDEFINED, read, 0, count(*previous));
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.trace);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.traceLayout, 0, 1, &trace[write], 0,
                                        nullptr);
                vkCmdDispatchIndirect(cmd, arguments.buffer, 0);
                storageTransition(cmd, result.image, false);
            }});

    // The following scene pass reuses the two front-surface attachments and depth.
    constexpr auto tests =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    ready.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, stage | tests, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | tests, 0, 1,
                         &ready, 0, nullptr, 0, nullptr);
}

void ReflectionPass::Camera::submitted() noexcept {
    accepted = pending;
}
} // namespace engine::gpu::vk
