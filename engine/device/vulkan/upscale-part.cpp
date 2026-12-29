// SPDX-License-Identifier: MIT
#include "upscale-part.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto image = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto coverage = VK_FORMAT_R8G8_UNORM;

// Keep the scene, motion and depth produced by the opaque pass. Clear only
// the mask, even on a frame without transparent draws, then sample all four.
Pass coveragePass(Context& ctx, bool keepMask = false) {
    constexpr auto load = VK_ATTACHMENT_LOAD_OP_LOAD;
    constexpr auto clear = VK_ATTACHMENT_LOAD_OP_CLEAR;
    const auto attachment = [](VkFormat format, VkAttachmentLoadOp op) {
        return VkAttachmentDescription{0,
                                       format,
                                       VK_SAMPLE_COUNT_1_BIT,
                                       op,
                                       VK_ATTACHMENT_STORE_OP_STORE,
                                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                       op == load ? sampled : VK_IMAGE_LAYOUT_UNDEFINED,
                                       sampled};
    };
    const VkAttachmentDescription attachments[]{attachment(hdr, load), attachment(hdr, load),
                                                attachment(coverage, keepMask ? load : clear),
                                                attachment(depthFormat(ctx), load)};
    const VkAttachmentReference colors[]{{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                         {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                         {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    const VkAttachmentReference depth{3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 3;
    subpass.pColorAttachments = colors;
    subpass.pDepthStencilAttachment = &depth;
    constexpr auto raster = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    constexpr auto shaders = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr auto writes =
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr auto reads = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    const VkSubpassDependency dependencies[]{
        {VK_SUBPASS_EXTERNAL, 0, raster | shaders, raster, writes | VK_ACCESS_SHADER_READ_BIT,
         reads | writes},
        {0, VK_SUBPASS_EXTERNAL, raster, shaders, writes, VK_ACCESS_SHADER_READ_BIT}};
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    info.attachmentCount = 4;
    info.pAttachments = attachments;
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = 2;
    info.pDependencies = dependencies;
    return Pass::make(ctx.device, "Create Vulkan upscaling mask pass", vkCreateRenderPass, &info);
}

// Render-grid depth in alpha and confidence-weighted, pre-exposure-independent
// reflected radiance in RGB. Compare the old picture before replacing it.
struct ReflectionMasks {
    VkDevice device;
    Image before;
    Pass maskPass, savePass, keep;
    Framebuffer response, snapshot;
    Program remember, mask, save;
    Pool descriptors;
    VkDescriptorSet copySet{}, maskSet{}, saveSet{};

    ReflectionMasks(Context& ctx, const std::filesystem::path& directory, const Buffer& frame,
                    const Buffer& bridge, const Image& scene, const Image& motion, const Image& masks,
                    VkExtent2D extent, VkDescriptorSetLayout composeBindings,
                    VkDescriptorSetLayout finishBindings, VkPipelineLayout composeLayout,
                    VkPipelineLayout finishLayout, VkShaderModule vs)
        : device(ctx.device), before(ctx, extent, hdr,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT),
          maskPass(colorPass(device, VK_FORMAT_UNDEFINED, sampled, coverage)),
          savePass(overlayPass(device, hdr)), keep(coveragePass(ctx, true)),
          response(framebuffer(device, maskPass, extent, std::array{masks.view})),
          snapshot(framebuffer(device, savePass, extent, std::array{before.view})) {
        const auto load = [&](const char* name) { return shader(device, directory / name); };
        remember = computePipeline(device, composeLayout, load("upscale-snapshot.spv"));
        const auto fullscreen = [&](VkRenderPass pass, VkShaderModule ps, bool preserve) {
            return graphics(device, {.pass = pass,
                                     .layout = finishLayout,
                                     .vs = vs,
                                     .ps = ps,
                                     .mesh = false,
                                     .twoSided = true,
                                     .depth = false,
                                     .preserveAlpha = preserve});
        };
        mask = fullscreen(maskPass, load("upscale-reflection-mask.spv"), false);
        save = fullscreen(savePass, load("upscale-reflection-snapshot.spv"), true);
        descriptors = descriptorPool(device, 3, {{uniform, 6}, {texture, 8}, {image, 1}});
        const auto inputs = [&](VkDescriptorSetLayout layout) {
            const auto binding = allocate(device, descriptors, layout);
            bindBuffer(device, binding, 0, uniform, frame);
            bindTexture(device, binding, 2, motion.view);
            bindBuffer(device, binding, 4, uniform, bridge);
            return binding;
        };
        copySet = inputs(composeBindings);
        bindTexture(device, copySet, 1, scene.view);
        bindStorageImage(device, copySet, 3, before.view);
        maskSet = inputs(finishBindings);
        bindTexture(device, maskSet, 3, before.view);
        saveSet = inputs(finishBindings);
        bindTexture(device, saveSet, 3, motion.view);
    }

    void encode(VkCommandBuffer cmd, VkPipelineLayout composeLayout, VkPipelineLayout finishLayout,
                VkImageView reflected, bool reuse) const {
        const auto extent = before.extent;
        const auto fullscreen = [&](VkRenderPass pass, VkFramebuffer frame, VkPipeline pipeline,
                                    VkDescriptorSet set) {
            bindTexture(device, set, 1, reflected);
            beginPass(cmd, pass, frame, extent, {}, false, -1.f);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, finishLayout, 0, 1, &set, 0,
                                    nullptr);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
        };
        if (reuse)
            fullscreen(maskPass, response, mask, maskSet);
        // Keep the receiver's depth before transparent draws invalidate its
        // motion. Discard the old snapshot only after the mask has read it.
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.image = before.image;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        constexpr auto cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto color = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | color, cs, 0, 0, nullptr, 0,
                             nullptr, 1, &barrier);
        dispatch(cmd, composeLayout, remember, copySet, (extent.width + 7) / 8, (extent.height + 7) / 8);
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.newLayout = sampled;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, cs, color, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        fullscreen(savePass, snapshot, save, saveSet);
    }
};

struct alignas(16) Bridge {
    upscaling::Extent render, displaySize;
    uint32_t fromFsr, photometric;
    uint32_t padding[2]{};
};
static_assert(sizeof(Bridge) == 32);
} // namespace

UpscaleCamera::UpscaleCamera(Context& ctx, const std::filesystem::path& directory, const Quality& quality,
                             Graphics base, const std::string& vertex, const std::string& pixel,
                             const std::string& host, VkRenderPass depth)
    : pass(coveragePass(ctx)) {
    const auto d = ctx.device;
    const auto load = [&](const std::string& name) { return shader(d, directory / (name + ".spv")); };
    const auto vs = load(vertex), opaque = load("upscale-camera-" + pixel);
    base.vs = vs;
    base.ps = opaque;
    base.upscale = true;
    solids.build(d, base, quality, directory, "scene", host);
    if (quality.shadowPages && quality.diffuseGrid && !quality.differentialMotion) {
        // The prepass placed the probes for the visible front surface. Keep
        // the upscaler's material bias, but skip a second per-pixel search.
        auto front = base;
        front.cameraParts =
            (base.cameraParts ? base.cameraParts : unsigned(detail::PART_ALL)) & ~detail::PART_PROBES;
        pointSolids.emplace().build(d, front, quality, directory, "scene", host);
    }
    if (depth) {
        const auto cut = load("upscale-camera-cut-depth-ps");
        auto first = base;
        first.pass = depth;
        first.ps = cut;
        first.dual = false;
        first.depthOnly = true;
        holes.build(d, first, quality, directory, "scene", "cut-depth-ps");
    }
    const auto transparent = load("upscale-camera-blend-" + pixel);
    base.ps = transparent;
    base.pass = pass;
    base.blended = true;
    base.emitter = true;
    blends.build(d, base, quality, directory, "scene", host);
    base.invalidateMotion = true;
    emitters.build(d, base, quality, directory, "scene", host);
}

struct UpscalePart::State {
    Extent render, displaySize;
    UpscaleFormatTier tier;
    const UpscaleCamera* camera;
    Buffer bridge;
    SetLayout composeBindings, finishBindings, exposureBindings;
    Layout composeLayout, finishLayout, linearLayout;
    Program compose, display, linear;
    Image color, masks, result;
    Framebuffer blended;
    Pool descriptors;
    VkDescriptorSet finishSet{}, composeSet{};
    std::unique_ptr<Fsr31> fsr;
    std::unique_ptr<ReflectionMasks> reflection;
    struct History {
        std::array<float, 2> jitter{};
        float seconds{}, gain = 1;
    } last, next;
    bool valid{};
    uint64_t charge{};

    State(Context& ctx, const std::filesystem::path& directory, const Buffer& frame, const Image& scene,
          const Image& motion, const Image& depth, VkRenderPass direct, VkRenderPass meter,
          const UpscaleCamera* programs, Extent r, Extent o, UpscaleFormatTier format, bool reflections)
        : render(r), displaySize(o), tier(format), camera(programs),
          bridge(ctx, sizeof(Bridge), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
        const auto d = ctx.device;
        const auto load = [&](const std::string& name) { return shader(d, directory / (name + ".spv")); };
        const bool active = format != UpscaleFormatTier::none;
        const Bridge data{r, o, unsigned(active), 1};
        bridge.write(&data, sizeof(data));
        descriptors = descriptorPool(d, 2, {{uniform, 4}, {texture, 5}, {image, 1}});
        if (active) {
            if (!camera)
                throw std::logic_error("Missing Vulkan upscaling camera");
            constexpr auto usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            const VkExtent2D extent{r.width, r.height};
            color = Image(ctx, extent, hdr, usage);
            result = Image(ctx, scene.extent, hdr, usage);
            masks = Image(ctx, scene.extent, coverage,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            blended = framebuffer(d, camera->pass, scene.extent,
                                  std::array{scene.view, motion.view, masks.view, depth.view});
            composeBindings = descriptorLayout(d, {{0, uniform, compute},
                                                   {1, texture, compute},
                                                   {2, texture, compute},
                                                   {3, image, compute},
                                                   {4, uniform, compute}});
            composeLayout = pipelineLayout(d, {composeBindings});
            compose = computePipeline(d, composeLayout, load("upscale-compose"));
            composeSet = allocate(d, descriptors, composeBindings);
            bindBuffer(d, composeSet, 0, uniform, frame);
            bindTexture(d, composeSet, 1, scene.view);
            bindTexture(d, composeSet, 2, motion.view);
            bindStorageImage(d, composeSet, 3, color.view);
            bindBuffer(d, composeSet, 4, uniform, bridge);
            fsr = std::make_unique<Fsr31>(ctx, directory, tier);
            fsr->prepare(extent, scene.extent);
            fsr->bindInputs(color, depth, motion, masks, result);
            charge = upscaling::memory(render, displaySize, tier, reflections).totalBytes;
        }
        finishBindings = descriptorLayout(d, {{0, uniform, fragment},
                                              {1, texture, fragment},
                                              {2, texture, fragment},
                                              {3, texture, fragment},
                                              {4, uniform, fragment}});
        finishLayout = pipelineLayout(d, {finishBindings});
        finishSet = allocate(d, descriptors, finishBindings);
        bindBuffer(d, finishSet, 0, uniform, frame);
        bindTexture(d, finishSet, 1, scene.view);
        bindTexture(d, finishSet, 2, motion.view);
        bindTexture(d, finishSet, 3, active ? result.view : scene.view);
        bindBuffer(d, finishSet, 4, uniform, bridge);
        const auto vs = load("upscale-bridge-vs"), ps = load("upscale-finish-ps");
        Graphics g{.pass = direct,
                   .layout = finishLayout,
                   .vs = vs,
                   .ps = ps,
                   .mesh = false,
                   .twoSided = true,
                   .depth = false,
                   .dual = true};
        g.resolveOnly = ctx.features.independentBlend != VK_FALSE;
        display = graphics(d, g);
        if (reflections)
            reflection = std::make_unique<ReflectionMasks>(ctx, directory, frame, bridge, scene, motion,
                                                           masks, color.extent, composeBindings,
                                                           finishBindings, composeLayout, finishLayout, vs);
        if (meter) {
            exposureBindings = descriptorLayout(d, {{0, storage, fragment}});
            linearLayout = pipelineLayout(d, {finishBindings, exposureBindings});
            const auto shaderLinear = load("upscale-finish-linear-ps");
            g.pass = meter;
            g.layout = linearLayout;
            g.ps = shaderLinear;
            linear = graphics(d, g);
        }
    }
};

UpscalePart::UpscalePart(Context& ctx, const std::filesystem::path& directory, const Buffer& frame,
                         const Image& color, const Image& motion, const Image& depth, VkRenderPass direct,
                         VkRenderPass linear, const UpscaleCamera* programs, Extent render,
                         Extent displaySize, UpscaleFormatTier tier, bool reflections)
    : state(std::make_unique<State>(ctx, directory, frame, color, motion, depth, direct, linear, programs,
                                    render, displaySize, tier, reflections)) {}
UpscalePart::~UpscalePart() = default;

bool UpscalePart::matches(Extent render, Extent displaySize, UpscaleFormatTier tier,
                          bool reflections) const noexcept {
    return state->render == render && state->displaySize == displaySize && state->tier == tier &&
           bool(state->reflection) == reflections;
}
VkExtent2D UpscalePart::viewport() const noexcept {
    return {state->render.width, state->render.height};
}
bool UpscalePart::active() const noexcept {
    return bool(state->fsr);
}
uint64_t UpscalePart::bytes() const noexcept {
    return state->charge;
}

const Image& UpscalePart::feedback() const noexcept {
    return state->result;
}

VkImageView UpscalePart::previous() const noexcept {
    return state->valid ? state->result.view : VK_NULL_HANDLE;
}

void UpscalePart::beginMasks(VkCommandBuffer cmd, VkImageView reflected, bool reuse) const {
    const auto& p = *state;
    if (reflected) {
        p.reflection->encode(cmd, p.composeLayout, p.finishLayout, reflected, reuse);
        if (reuse) {
            // The transparent pipelines MAX-blend over reflection changes.
            beginPass(cmd, p.reflection->keep, p.blended, viewport(), {}, true, -1.f);
            return;
        }
    }
    // The third clear value is all zeros. The fourth attachment loads depth.
    beginPass(cmd, p.camera->pass, p.blended, viewport(), {}, true, 0.f);
}

void UpscalePart::encode(VkCommandBuffer cmd, const UpscaleFrame& plan, const detail::Constants& frame,
                         const render::Perspective& eye, bool reversed, bool reset) {
    auto& p = *state;
    const auto size = viewport();
    storageTransition(cmd, p.color.image, true);
    dispatch(cmd, p.composeLayout, p.compose, p.composeSet, (size.width + 7) / 8, (size.height + 7) / 8);
    storageTransition(cmd, p.color.image, false);
    const auto half = eye.halfExtent();
    float nearPlane = plan.clipPlanes.x, farPlane = plan.clipPlanes.y;
    if (reversed)
        std::swap(nearPlane, farPlane);
    const float q = farPlane / (nearPlane - farPlane);
    p.next = {
        {frame.jitter.x * size.width, frame.jitter.y * size.height}, frame.eyeTime.w, frame.reserved[1].x};
    reset |= !p.valid || p.next.seconds < p.last.seconds;
    upscaling::fsr31::Constants constants;
    constants.deviceToViewDepth = {-q, q * nearPlane, half.x, half.y};
    constants.tanHalfFov = half.x;
    // Camera motion already removes jitter and uses current-to-previous UV.
    constants.jitter = p.next.jitter;
    constants.previousJitter = reset ? p.next.jitter : p.last.jitter;
    constants.jitterPhaseCount = float(plan.phase);
    constants.deltaTime = reset ? 0.f : std::clamp(p.next.seconds - p.last.seconds, 0.f, 1.f);
    constants.deltaPreExposure = reset ? 1.f : p.next.gain / p.last.gain;
    constants.invertedDepth = reversed;
    constants.reset = reset;
    p.fsr->encode(cmd, constants);
}

void UpscalePart::finish(VkCommandBuffer cmd, VkDescriptorSet exposure) const {
    const auto& p = *state;
    const std::array sets{p.finishSet, exposure};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, exposure ? p.linear : p.display);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, exposure ? p.linearLayout : p.finishLayout,
                            0, exposure ? 2 : 1, sets.data(), 0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void UpscalePart::submitted() noexcept {
    auto& p = *state;
    if (p.fsr) {
        p.fsr->submitted();
        p.last = p.next;
        p.valid = true;
    }
}
void UpscalePart::reset() noexcept {
    if (state->fsr)
        state->fsr->reset();
    state->valid = false;
}
} // namespace engine::gpu::vk
