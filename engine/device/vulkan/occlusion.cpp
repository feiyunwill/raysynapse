// SPDX-License-Identifier: MIT
#include "occlusion.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;

void publish(VkCommandBuffer cmd) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1,
                         &memory, 0, nullptr, 0, nullptr);
}
} // namespace

Occlusion::Occlusion(Context& ctx, const Config& config, unsigned samples, bool grid,
                     std::string_view airPrefix)
    : empty(ctx, grid && !airPrefix.empty() ? 64 : 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
    constexpr std::array<unsigned, 16> zero{};
    empty.write(zero.data(), size_t(empty.size));
    const auto d = ctx.device;
    bindings = descriptorLayout(d, {{0, uniform, compute},
                                    {1, texture, compute},
                                    {2, texture, compute},
                                    {3, storage, compute},
                                    {4, storage, compute},
                                    {5, storage, compute},
                                    {6, storage, compute},
                                    {7, VK_DESCRIPTOR_TYPE_SAMPLER, compute}});
    layout = pipelineLayout(d, {bindings});
    if (grid && !airPrefix.empty()) {
        // The cloud map and the filter output are never needed by the same
        // dispatch. Split them to stay within four storage buffers per stage.
        rayBindings = descriptorLayout(d, {{0, uniform, compute},
                                           {1, texture, compute},
                                           {3, storage, compute},
                                           {4, storage, compute},
                                           {6, storage, compute},
                                           {7, VK_DESCRIPTOR_TYPE_SAMPLER, compute},
                                           {8, storage, compute}});
        rayLayout = pipelineLayout(d, {rayBindings});
    }
    const auto program = [&](std::string pass, bool trace = false) {
        const auto name = (trace ? std::string(airPrefix) : "") + "ambient-occlusion-" + pass +
                          (samples == 4 ? "4.spv" : ".spv");
        return computePipeline(ctx, trace && rayLayout ? rayLayout.value : layout.value,
                               shader(d, config.shaderDirectory / name));
    };
    horizon = program("horizon");
    if (grid) {
        traced = program("traced", true);
        pointRays = program("point-rays", true);
        pointFilter = program("point-filter");
        pointSmooth = computePipeline(
            ctx, layout, shader(d, config.shaderDirectory / "ambient-occlusion-point-smooth.spv"));
    }
    filter = program("filter");
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    nearest = Sampler::make(d, "Create Vulkan depth gather sampler", vkCreateSampler, &info);
}

void Occlusion::Camera::prepare(const Occlusion& programs, Context& ctx, const render::FrameView& view,
                                detail::Constants& frame, const Effects& effects, bool cut, bool reverse,
                                const Image& depth, const Image& motion, VkDescriptorSet scene,
                                const Buffer* probes, bool lampMoved, LightPointState atPoints,
                                unsigned firstByte, bool mirror, const Buffer* cloudShadow) {
    const auto d = ctx.device;
    // The full-size attachments may contain a reduced scene viewport.
    const auto width = unsigned(view.screen.x), height = unsigned(view.screen.y);
    // The shared fallback uses the high horizon tier when there are no probe trees.
    settings = detail::supportedOcclusion(effects.ambientOcclusion, probes != nullptr);
    raysAtPoints = atPoints.occlusion && settings.quality == OcclusionQuality::traced;
    if (atPoints.occlusion && !raysAtPoints) {
        // The horizon kernels wrote this camera's points directly into its
        // light buffer. No pixel field is retained across the path change.
        frame.occlusion = detail::pointOcclusion(settings.strength, firstByte / 4, width, height);
        bindBuffer(d, scene, 13, storage, programs.empty);
        *this = Camera{};
        return;
    }
    step = detail::occlusionStep(track, settings, width, height, cut, view.reset,
                                 detail::occlusionCamera(view.inverseVP, glm::vec3(view.eyeTime)),
                                 view.sampling == render::Sampling::temporal, raysAtPoints && !mirror);
    if (!step.run) {
        bindBuffer(d, scene, 13, storage, programs.empty);
        return;
    }
    const auto count = detail::occlusionRaw(width, height, raysAtPoints, scratch.size / 4);
    const VkDeviceSize bytes = (uint64_t(width) * height + detail::occlusionHeader) * 4;
    detail::requireBuffer(count * 4, ctx.properties.limits.maxStorageBufferRange,
                          "Vulkan ambient occlusion scratch");
    if (fields[0].size < bytes) {
        detail::requireBuffer(bytes, ctx.properties.limits.maxStorageBufferRange,
                              "Vulkan ambient occlusion fields");
        // Grow only after a larger viewport is selected. Keep the existing
        // bindings usable until every allocation and descriptor has succeeded.
        Camera next;
        next.uniforms = Buffer(ctx, sizeof(detail::OcclusionFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        next.scratch = Buffer(ctx, count * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::Placement::local);
        for (auto& field : next.fields)
            field = Buffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::Placement::local);
        const unsigned groups = programs.rayBindings ? 3u : 2u;
        next.pool = descriptorPool(d, groups,
                                   {{uniform, groups},
                                    {texture, 2 * groups},
                                    {storage, 4 * groups},
                                    {VK_DESCRIPTOR_TYPE_SAMPLER, groups}});
        if (programs.rayBindings) {
            next.rays = allocate(d, next.pool, programs.rayBindings);
            bindBuffer(d, next.rays, 0, uniform, next.uniforms);
            bindTexture(d, next.rays, 1, depth.view);
            bindSampler(d, next.rays, 7, programs.nearest);
        }
        for (unsigned i = 0; i < 2; ++i) {
            const auto set = next.sets[i] = allocate(d, next.pool, programs.bindings);
            bindBuffer(d, set, 0, uniform, next.uniforms);
            bindTexture(d, set, 1, depth.view);
            bindBuffer(d, set, 3, storage, next.scratch);
            bindBuffer(d, set, 4, storage, next.fields[1 - i]);
            bindBuffer(d, set, 5, storage, next.fields[i]);
            bindSampler(d, set, 7, programs.nearest);
        }
        next.step = step;
        next.settings = settings;
        next.raysAtPoints = raysAtPoints;
        next.track.frames = track.frames;
        *this = std::move(next);
    } else if (scratch.size < count * 4) {
        // Switching to a ray per pixel grows scratch independently of the
        // full-size fields. Keep their history when the camera is unchanged.
        scratch = Buffer(ctx, count * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::Placement::local);
        for (auto set : sets)
            bindBuffer(d, set, 3, storage, scratch);
    }
    frame.occlusion = detail::occlusionConstant(step, settings, width, height);
    bindBuffer(d, scene, 13, storage,
               step.apply || step.current ? fields[step.cameraField()] : programs.empty);
    // A fresh field never reads motion. The camera has not rendered it yet,
    // so bind the readable multisample-compatible depth image in its place.
    bindTexture(d, sets[step.write], 2, step.current ? depth.view : motion.view);
    auto lens = detail::occlusionFrame(frame.vp, glm::vec3(frame.eyeTime), {frame.jitter.z, frame.jitter.w},
                                       width, height, settings, step.history, step.history,
                                       unsigned(frame.temporal.y), reverse);
    // A changed emitter shortens the history. Match the probe table address
    // used by the camera, in words. The allocation may have grown this frame.
    bindBuffer(d, sets[step.write], 6, storage, probes ? *probes : programs.empty);
    if (settings.quality == OcclusionQuality::traced) {
        if (rays) {
            bindBuffer(d, rays, 3, storage, scratch);
            bindBuffer(d, rays, 4, storage, fields[1 - step.write]);
            bindBuffer(d, rays, 6, storage, probes ? *probes : programs.empty);
            bindBuffer(d, rays, 8, storage, cloudShadow ? *cloudShadow : programs.empty);
        }
        lens.control.y = lampMoved ? 5.f : 15.f;
        lens.control.z = float(step.frame);
        lens.depth.w = -frame.bounce.w;
        if (raysAtPoints)
            lens.eye.w = float(firstByte / 4);
    }
    uniforms.write(&lens, sizeof(lens));
}

void Occlusion::Camera::encode(const Occlusion& programs, VkCommandBuffer cmd, VkExtent2D extent) {
    if (!step.run)
        return;
    const auto x = (extent.width + 7) / 8, y = (extent.height + 7) / 8;
    const bool cloud = rays && settings.quality == OcclusionQuality::traced;
    const auto activeLayout = cloud ? programs.rayLayout.value : programs.layout.value;
    const auto first = cloud ? rays : sets[step.write];
    if (raysAtPoints) {
        const auto blocks = detail::pointLayout(extent.width, extent.height);
        const auto columns = (blocks.across + 7) / 8, rows = (blocks.down + 7) / 8;
        dispatch(cmd, activeLayout, programs.pointRays, first, columns, rows, detail::pointLayers);
        publish(cmd);
        dispatch(cmd, programs.layout, programs.pointSmooth, sets[step.write], columns, rows,
                 detail::pointLayers);
        publish(cmd);
    } else {
        const auto& pass = settings.quality == OcclusionQuality::traced ? programs.traced : programs.horizon;
        dispatch(cmd, activeLayout, pass, first, x, y);
        publish(cmd);
    }
    dispatch(cmd, programs.layout, raysAtPoints ? programs.pointFilter : programs.filter, sets[step.write], x,
             y);
    publish(cmd);
}

void Occlusion::Camera::submitted(VkExtent2D extent) {
    if (step.run)
        detail::occlusionRecorded(track, settings, extent.width, extent.height, step);
    else
        track.valid = false;
}

Pass depthOnlyPass(VkDevice device, VkFormat depth, VkSampleCountFlagBits samples, bool load) {
    const VkAttachmentDescription z{0,
                                    depth,
                                    samples,
                                    load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
                                    VK_ATTACHMENT_STORE_OP_STORE,
                                    VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                    VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                    load ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkAttachmentReference attachment{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &attachment;
    const auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    const VkSubpassDependency ready{0,
                                    VK_SUBPASS_EXTERNAL,
                                    tests,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT};
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    // A second prepass may reuse depth just sampled by the visibility
    // pyramid or written by the reflection surface pass.
    const VkSubpassDependency reuse{VK_SUBPASS_EXTERNAL,
                                    0,
                                    tests | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    tests,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    const std::array dependencies{reuse, ready};
    info.attachmentCount = info.subpassCount = 1;
    info.dependencyCount = uint32_t(dependencies.size());
    info.pAttachments = &z;
    info.pSubpasses = &subpass;
    info.pDependencies = dependencies.data();
    return Pass::make(device, load ? "Create Vulkan depth load prepass" : "Create Vulkan depth prepass",
                      vkCreateRenderPass, &info);
}

Contacts::Contacts(Context& ctx, const Config& config, VkSampleCountFlagBits samples)
    : device(ctx.device),
      stride((std::max)(VkDeviceSize(256), ctx.properties.limits.minUniformBufferOffsetAlignment)) {
    bindings =
        descriptorLayout(device, {{0, uniform, compute}, {1, texture, compute}, {3, storage, compute}});
    layout = pipelineLayout(device, {bindings});
    const auto kernel = [&](std::string pass) {
        const auto name = "contact-" + pass + (samples == VK_SAMPLE_COUNT_4_BIT ? "4.spv" : ".spv");
        return computePipeline(ctx, layout, shader(device, config.shaderDirectory / name));
    };
    clear = kernel("clear");
    march = kernel("shadows");
    pool = descriptorPool(device, capacity * flights,
                          {{uniform, capacity * flights},
                           {texture, capacity * flights},
                           {storage, capacity * flights}});
    for (unsigned k = 0; k < flights; ++k) {
        uniforms[k] = Buffer(ctx, stride * capacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        for (unsigned i = 0; i < capacity; ++i) {
            sets[k][i] = allocate(device, pool, bindings);
            bindBuffer(device, sets[k][i], 0, uniform, uniforms[k], i * stride, sizeof(detail::ContactFrame));
        }
    }
}

VkDeviceSize Contacts::prepare(const Effects& effects, detail::Constants& frame, VkExtent2D extent,
                               bool reverse, std::span<const uint32_t> lights,
                               std::span<const uint32_t> pages, unsigned first, VkDeviceSize limit,
                               unsigned flight) {
    activeSlot = flight;
    auto wanted = detail::contactShown(effects, frame, pages);
    // Keep a stable boundary independent of this frame's light binning. When
    // space runs short, the sun keeps its shade and lamps use their maps.
    const auto end = [&](bool lamps) {
        return first + detail::contactBytes(extent.width, extent.height, lamps);
    };
    wanted.lamps = wanted.lamps && end(true) <= limit;
    wanted.sun = wanted.sun && end(false) <= limit;
    active = wanted.any();
    plan = {};
    if (!active)
        return 0;
    if (lights.size_bytes() > first)
        throw std::invalid_argument("Vulkan contact shadow storage overlaps the light list");
    plan = detail::contactView(frame, effects, wanted, lights, pages, extent.width, extent.height, reverse,
                               first / 4);
    return end(wanted.lamps);
}

void beginDepth(VkCommandBuffer cmd, VkRenderPass depthPass, VkFramebuffer frame, VkExtent2D extent,
                bool reverse, bool load) {
    VkClearValue clearDepth{};
    clearDepth.depthStencil.depth = reverse ? 0.f : 1.f;
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = depthPass;
    pass.framebuffer = frame;
    pass.renderArea.extent = extent;
    pass.clearValueCount = load ? 0u : 1u;
    pass.pClearValues = load ? nullptr : &clearDepth;
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{0, float(extent.height), float(extent.width), -float(extent.height), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &pass.renderArea);
}

void Contacts::encode(VkCommandBuffer cmd, const Image& depth, const Buffer& lights,
                      const passes::mixed::Contacts& work) {
    for (unsigned i = 0; i < work.frames.size(); ++i) {
        uniforms[activeSlot].write(&work.frames[i], sizeof(detail::ContactFrame), size_t(i * stride));
        bindTexture(device, sets[activeSlot][i], 1, depth.view);
        bindBuffer(device, sets[activeSlot][i], 3, storage, lights);
    }
    // Only the checked tail changes. The light list and point field retain
    // their own producer scopes and are never part of a contact dispatch.
    const VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                      VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, lights.buffer,
                                      work.coverage.offset, work.coverage.size};
    for (const auto& step : work.dispatches()) {
        dispatch(cmd, layout, step.clear ? clear : march, sets[activeSlot][step.frame], step.x, step.y);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 1, &ready, 0, nullptr);
    }
}

void restoreDepth(VkCommandBuffer cmd, const Image& depth) {
    // Reuse prepass depth in the camera pass after the last compute read or depth load pass.
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = depth.image;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    constexpr auto range = passes::mixed::Contacts::depthRange;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, range.firstMip, range.mipCount, range.firstLayer, range.layerCount};
    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask =
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr auto tests =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | tests, tests, 0, 0, nullptr, 0, nullptr,
                         1, &barrier);
}
} // namespace engine::gpu::vk
