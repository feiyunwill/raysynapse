// SPDX-License-Identifier: MIT
#include "scatter.hpp"
#include <bit>

namespace engine::gpu::vk {
namespace {
namespace sc = passes::scatter;

std::uint64_t imageId(const Image& image) {
    return std::bit_cast<std::uint64_t>(image.image);
}
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

Pass surfacePass(VkDevice device, VkFormat depth, VkSampleCountFlagBits samples) {
    // Keep the solid camera colour, motion and depth. Zero only the two
    // diffuse targets so that the blur can skip non-scattering samples.
    const auto target = [&](VkFormat format, bool keep) {
        return VkAttachmentDescription{0,
                                       format,
                                       samples,
                                       keep ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
                                       VK_ATTACHMENT_STORE_OP_STORE,
                                       VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                       VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                       keep ? sampled : VK_IMAGE_LAYOUT_UNDEFINED,
                                       sampled};
    };
    const std::array attachments{target(hdr, true), target(hdr, true), target(hdr, false),
                                 target(output, false), target(depth, true)};
    std::array<VkAttachmentReference, 4> colors{};
    for (unsigned i = 0; i < colors.size(); ++i)
        colors[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference z{4, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = uint32_t(colors.size());
    subpass.pColorAttachments = colors.data();
    subpass.pDepthStencilAttachment = &z;
    constexpr VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    constexpr VkAccessFlags writes =
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags reads =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    const VkSubpassDependency dependencies[] = {
        {VK_SUBPASS_EXTERNAL, 0, stages, stages, writes, reads | writes},
        {0, VK_SUBPASS_EXTERNAL, stages,
         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, writes,
         VK_ACCESS_SHADER_READ_BIT}};
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    info.attachmentCount = uint32_t(attachments.size());
    info.pAttachments = attachments.data();
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = 2;
    info.pDependencies = dependencies;
    return Pass::make(device, "Create Vulkan scattering pass", vkCreateRenderPass, &info);
}

void bounds(VkCommandBuffer cmd, VkExtent2D extent) {
    const VkViewport viewport{0, float(extent.height), float(extent.width), -float(extent.height), 0, 1};
    const VkRect2D rect{{}, extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &rect);
}
} // namespace

ScatterPass::ScatterPass(Context& ctx, const Config& config, const Quality& quality, VkFormat depth)
    : samples(quality.sceneSamples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT) {
    const auto device = ctx.device;
    surfaces = surfacePass(device, depth, samples);
    linear = sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    blur = colorPass(device, VK_FORMAT_UNDEFINED, sampled, hdr);
    combine = colorPass(device, VK_FORMAT_UNDEFINED, sampled, hdr, false, samples, false, false, false, false,
                        {.resume = true});
    const auto vs = shader(device, config.shaderDirectory / "scatter-vs.spv");
    const auto make = [&](sc::Kernel kernel, std::initializer_list<Slot> slots) {
        const auto program = sc::programs[unsigned(kernel)];
        const bool add = program.additive;
        auto& step = steps[unsigned(kernel)];
        step.bindings = descriptorLayout(device, slots);
        step.layout = pipelineLayout(device, {step.bindings});
        const std::string suffix = program.perSample && samples == VK_SAMPLE_COUNT_4_BIT ? "4-ps.spv" : "-ps.spv";
        const auto ps = shader(device, config.shaderDirectory / (program.name + suffix));
        // psAlong emits a signed difference with zero alpha. Premultiplied
        // blending therefore adds it while preserving the original coverage.
        step.pipeline = graphics(ctx, {.pass = add ? combine.value : blur.value,
                                          .layout = step.layout,
                                          .vs = vs,
                                          .ps = ps,
                                          .mesh = false,
                                          .twoSided = true,
                                          .depth = false,
                                          .blended = add,
                                          .premultiplied = add,
                                          .samples = add ? samples : VK_SAMPLE_COUNT_1_BIT,
                                          .preserveAlpha = add});
    };
    constexpr Slot constants{0, uniform, fragment}, light{1, texture, fragment}, tint{2, texture, fragment},
        motion{3, texture, fragment}, original{4, texture, fragment}, horizontal{5, texture, fragment},
        smooth{6, filter, fragment};
    make(sc::Kernel::gather, {light, motion});
    make(sc::Kernel::across, {constants, light, tint, original, smooth});
    make(sc::Kernel::along, {constants, light, tint, original, horizontal, smooth});
    make(sc::Kernel::halve, {constants, original});
}

ScatterPass::Camera::Camera(Context& ctx, const ScatterPass& pass, const Image& color, const Image& motion,
                            const Image& depth) {
    const auto device = ctx.device;
    const auto size = color.extent;
    bound = {imageId(color), imageId(motion), imageId(depth)};
    views = {color.view, motion.view, depth.view};
    const glm::uvec2 view(size.width, size.height);
    const VkExtent2D padded{detail::scatterPadded(view.x, view), detail::scatterPadded(view.y, view)};
    const auto count = detail::scatterLevels(view);
    cost = detail::scatterBytes(view.x, view.y, uint32_t(pass.samples));
    constants = Buffer(ctx, sizeof(frame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    lit = Image(ctx, size, hdr, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, pass.samples);
    pigment = Image(ctx, size, output, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, pass.samples);
    separate = framebuffer(device, pass.surfaces, size,
                           std::array{color.view, motion.view, lit.view, pigment.view, depth.view});
    camera = framebuffer(device, pass.combine, size, std::array{color.view});
    pool =
        descriptorPool(device, 2 * count + 1, {{uniform, 2 * count}, {texture, 2 * count + 7}, {filter, 2}});
    for (unsigned axis = 0; axis < 2; ++axis) {
        light[axis] = Image(ctx, padded, hdr, usage, VK_IMAGE_ASPECT_COLOR_BIT, count);
        auto& chain = levels[axis];
        chain.resize(count);
        for (unsigned i = 0; i < count; ++i) {
            auto& target = chain[i];
            target.extent = {padded.width >> i, padded.height >> i};
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = light[axis].image;
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = hdr;
            info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, i, 1, 0, 1};
            target.image = View::make(device, "Create Vulkan scatter mip", vkCreateImageView, &info);
            target.target = framebuffer(device, pass.blur, target.extent, std::array{target.image.value});
            if (i) {
                target.set = allocate(device, pool, pass.steps[unsigned(sc::Kernel::halve)].bindings);
                bindBuffer(device, target.set, 0, uniform, constants);
                bindTexture(device, target.set, 4, chain[i - 1].image);
            }
        }
    }
    const auto start = levels[0][0].set = allocate(device, pool, pass.steps[unsigned(sc::Kernel::gather)].bindings);
    bindTexture(device, start, 1, lit.view);
    bindTexture(device, start, 3, motion.view);
    const auto spread = [&](const Step& step) {
        const auto set = allocate(device, pool, step.bindings);
        bindBuffer(device, set, 0, uniform, constants);
        bindTexture(device, set, 1, lit.view);
        bindTexture(device, set, 2, pigment.view);
        bindTexture(device, set, 4, light[0].view);
        bindSampler(device, set, 6, pass.linear);
        return set;
    };
    levels[1][0].set = spread(pass.steps[unsigned(sc::Kernel::across)]);
    add = spread(pass.steps[unsigned(sc::Kernel::along)]);
    bindTexture(device, add, 5, light[1].view);
}

void ScatterPass::Camera::check(const Image& color, const Image& motion, const Image& depth) const {
    bound.check({imageId(color), imageId(motion), imageId(depth)});
    if (views != std::array{color.view, motion.view, depth.view})
        throw std::invalid_argument("Vulkan scattering framebuffer has stale camera views");
}

void ScatterPass::Camera::prepare(std::span<const glm::vec3> profiles, const glm::mat4& vp,
                                  VkExtent2D viewport) {
    const auto describe = [](const Image& image, unsigned mips = 1) {
        return sc::Image{imageId(image), {image.extent.width, image.extent.height}, unsigned(image.sampleCount), mips};
    };
    const sc::Storage scratch{describe(lit), describe(pigment),
                              {describe(light[0], unsigned(levels[0].size())),
                               describe(light[1], unsigned(levels[1].size()))}};
    schedule.emplace(bound, scratch, glm::uvec2(lit.extent.width, lit.extent.height),
                     glm::uvec2(viewport.width, viewport.height), unsigned(lit.sampleCount));
    frame.profiles(profiles);
    frame.view(vp, {viewport.width, viewport.height}, {lit.extent.width, lit.extent.height});
    constants.write(&frame, sizeof(frame));
    area = viewport;
}

void ScatterPass::Camera::begin(const ScatterPass& pass, VkCommandBuffer cmd) const {
    const VkClearValue values[4]{};
    VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    info.renderPass = pass.surfaces;
    info.framebuffer = separate;
    info.renderArea.extent = area;
    info.clearValueCount = 4;
    info.pClearValues = values;
    vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
    bounds(cmd, area);
}

void ScatterPass::Camera::finish(const ScatterPass& pass, VkCommandBuffer cmd) const {
    vkCmdEndRenderPass(cmd);
    const auto draw = [&](const Step& step, VkDescriptorSet set) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, step.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, step.layout, 0, 1, &set, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
    };
    schedule.value().record([&](sc::Step step) {
        const auto& program = pass.steps[unsigned(step.kernel)];
        if (step.kernel == sc::Kernel::along) {
            beginPass(cmd, pass.combine, camera, area, {}, false, -1);
            return draw(program, add);
        }
        const auto& level = levels[step.axis][step.level];
        // Clear the entire padded level. The reduction reads a guard
        // texel beyond the view to reject depth discontinuities.
        beginPass(cmd, pass.blur, level.target, level.extent, {}, false, -1);
        bounds(cmd, {step.viewport.x, step.viewport.y});
        draw(program, level.set);
    });
}
} // namespace engine::gpu::vk
