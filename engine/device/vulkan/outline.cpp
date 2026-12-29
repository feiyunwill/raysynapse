// SPDX-License-Identifier: MIT
#include "outline.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto markUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr auto colorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr auto shapeFormat = VK_FORMAT_R8G8_UNORM;
constexpr auto distanceFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;

VkFormat markFormat(const Context& context, VkSampleCountFlagBits samples) {
    for (auto format : {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT}) {
        VkImageFormatProperties limits{};
        const auto status = vkGetPhysicalDeviceImageFormatProperties(
            context.physical, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, markUsage, 0, &limits);
        if (status == VK_ERROR_FORMAT_NOT_SUPPORTED)
            continue;
        check(status, "Query Vulkan outline depth and stencil support");
        if (limits.sampleCounts & samples)
            return format;
    }
    throw std::invalid_argument("No sampled Vulkan depth/stencil format for Quality::outlineSamples");
}

Pass markPass(VkDevice device, VkFormat format, VkSampleCountFlagBits samples) {
    const VkAttachmentDescription z{0,
                                    format,
                                    samples,
                                    VK_ATTACHMENT_LOAD_OP_CLEAR,
                                    VK_ATTACHMENT_STORE_OP_STORE,
                                    VK_ATTACHMENT_LOAD_OP_CLEAR,
                                    VK_ATTACHMENT_STORE_OP_STORE,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    sampled};
    const VkAttachmentReference attachment{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &attachment;
    const VkSubpassDependency visible{0,
                                      VK_SUBPASS_EXTERNAL,
                                      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                          VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT,
                                      0};
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    info.attachmentCount = info.subpassCount = info.dependencyCount = 1;
    info.pAttachments = &z;
    info.pSubpasses = &subpass;
    info.pDependencies = &visible;
    return Pass::make(device, "Create Vulkan outline marking pass", vkCreateRenderPass, &info);
}

void region(VkCommandBuffer cmd, glm::uvec4 area) {
    const VkViewport viewport{float(area.x), float(area.y + area.w), float(area.z), -float(area.w), 0, 1};
    const VkRect2D rect{{int32_t(area.x), int32_t(area.y)}, {area.z, area.w}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &rect);
}
} // namespace

OutlinePass::OutlinePass(Context& ctx, const Config& config, unsigned count, const Geometry& geometry,
                         VkSampler wrap, VkRenderPass overlay)
    : samples(count == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT), format(markFormat(ctx, samples)),
      marking(markPass(ctx.device, format, samples)),
      shapes(colorPass(ctx.device, VK_FORMAT_UNDEFINED, sampled, shapeFormat)),
      distances(colorPass(ctx.device, VK_FORMAT_UNDEFINED, sampled, distanceFormat)),
      page(ctx, sizeof(detail::PageFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
      frame(ctx, sizeof(detail::OutlineFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
    const auto d = ctx.device;
    const auto load = [&](const char* name) { return shader(d, config.shaderDirectory / name); };
    pool = descriptorPool(d, 4, {{uniform, 4}, {storage, 1}, {filter, 1}, {texture, 6}});
    markBindings = descriptorLayout(d, {{0, uniform}, {1, storage}, {2, filter, fragment}});
    markLayout = pipelineLayout(d, {markBindings, geometry.materials});
    markSet = allocate(d, pool, markBindings);
    bindBuffer(d, markSet, 0, uniform, page);
    bindSampler(d, markSet, 2, wrap);
    const auto vs = load("page-vs.spv"), ps = load("page-ps.spv");
    for (unsigned i = 0; i < 2; ++i)
        marks[i] = graphics(d, {.pass = marking,
                                .layout = markLayout,
                                .vs = vs,
                                .ps = ps,
                                .twoSided = i != 0,
                                .samples = samples,
                                .compare = VK_COMPARE_OP_GREATER_OR_EQUAL,
                                .depthOnly = true,
                                .markStencil = true});

    const auto cover = load("outline-vs.spv");
    const auto screen = [&](Screen& pass, std::initializer_list<Slot> slots, VkRenderPass target,
                            const char* name, bool blend = false) {
        pass.bindings = descriptorLayout(d, slots);
        pass.layout = pipelineLayout(d, {pass.bindings});
        pass.set = allocate(d, pool, pass.bindings);
        bindBuffer(d, pass.set, 0, uniform, frame);
        pass.pipeline = graphics(d, {.pass = target,
                                     .layout = pass.layout,
                                     .vs = cover,
                                     .ps = load(name),
                                     .mesh = false,
                                     .twoSided = true,
                                     .depth = false,
                                     .blended = blend});
    };
    screen(find,
           {{0, uniform, fragment}, {1, texture, fragment}, {2, texture, fragment}, {3, texture, fragment}},
           shapes, count == 4 ? "outline-find4-ps.spv" : "outline-find-ps.spv");
    screen(spread, {{0, uniform, fragment}, {4, texture, fragment}}, distances, "outline-spread-ps.spv");
    screen(show, {{0, uniform, fragment}, {4, texture, fragment}, {5, texture, fragment}}, overlay,
           "outline-show-ps.spv", true);
}

void OutlinePass::enableHdr(const std::filesystem::path& directory, VkRenderPass target) {
    if (extended)
        return;
    const auto d = show.layout.device;
    extended = graphics(d, {.pass = target,
                            .layout = show.layout,
                            .vs = shader(d, directory / "outline-vs.spv"),
                            .ps = shader(d, directory / "outline-show-ps.spv"),
                            .mesh = false,
                            .twoSided = true,
                            .depth = false,
                            .blended = true});
}

std::uint64_t OutlinePass::bytes() const noexcept {
    const auto [w, h] = images.marked.extent;
    const auto extra = format == VK_FORMAT_D32_SFLOAT_S8_UINT ? uint64_t(w) * h * 4 * unsigned(samples) : 0;
    return detail::outlineBytes({w, h}, unsigned(samples)) + extra;
}

void OutlinePass::reserve(Context& ctx, glm::uvec2 size) {
    const auto d = ctx.device;
    const VkExtent2D extent{size.x, size.y};
    Images next;
    next.marked = Image(ctx, extent, format, markUsage,
                        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1, 1, samples);
    next.found = Image(ctx, extent, shapeFormat, colorUsage);
    next.nearest = Image(ctx, extent, distanceFormat, colorUsage);
    const auto plane = [&](VkImageAspectFlags aspect) {
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = next.marked.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = format;
        info.subresourceRange = {aspect, 0, 1, 0, 1};
        return View::make(d, "Create Vulkan outline plane", vkCreateImageView, &info);
    };
    next.depth = plane(VK_IMAGE_ASPECT_DEPTH_BIT);
    next.stencil = plane(VK_IMAGE_ASPECT_STENCIL_BIT);
    next.markFrame = framebuffer(d, marking, extent, std::array{next.marked.view});
    next.shapeFrame = framebuffer(d, shapes, extent, std::array{next.found.view});
    next.distanceFrame = framebuffer(d, distances, extent, std::array{next.nearest.view});
    images = std::move(next);
    bindTexture(d, find.set, 1, images.depth);
    bindTexture(d, find.set, 2, images.stencil);
    bindTexture(d, spread.set, 4, images.found.view);
    bindTexture(d, show.set, 4, images.found.view);
    bindTexture(d, show.set, 5, images.nearest.view);
}

void OutlinePass::prepare(Context& ctx, const detail::OutlineWork& work, const detail::Constants& constants,
                          const Geometry& geometry, const Image& history, glm::uvec2 largest, float white) {
    const glm::uvec2 size{images.marked.extent.width, images.marked.extent.height};
    const auto next =
        detail::outlineImage(size, work.area, {history.extent.width, history.extent.height}, largest);
    if (size != next)
        reserve(ctx, next);
    detail::PageFrame cast{};
    cast.matrix = work.matrix;
    cast.motion = {constants.temporal.z, constants.eyeTime.w, 0, 0};
    page.write(&cast, sizeof(cast));
    auto values = work.frame;
    high = white > 0;
    values.other.z = white;
    frame.write(&values, sizeof(values));
    bindBuffer(ctx.device, markSet, 1, storage, geometry.instances);
    bindTexture(ctx.device, find.set, 3, history.view);
}

void OutlinePass::begin(VkCommandBuffer cmd, VkExtent2D extent) const {
    const VkClearValue clear{};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = marking;
    pass.framebuffer = images.markFrame;
    pass.renderArea.extent = extent;
    pass.clearValueCount = 1;
    pass.pClearValues = &clear;
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    region(cmd, {0, 0, extent.width, extent.height});
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, markLayout, 0, 1, &markSet, 0, nullptr);
}

void OutlinePass::Screen::draw(VkCommandBuffer cmd, VkPipeline alternate) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, alternate ? alternate : pipeline.value);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void OutlinePass::Screen::encode(VkCommandBuffer cmd, VkRenderPass pass, VkFramebuffer target,
                                 VkExtent2D extent) const {
    beginPass(cmd, pass, target, extent, {}, false, -1.f);
    draw(cmd);
    vkCmdEndRenderPass(cmd);
}

void OutlinePass::draw(VkCommandBuffer cmd, glm::uvec4 area, VkExtent2D outputExtent) const {
    region(cmd, area);
    show.draw(cmd, high ? extended.value : VK_NULL_HANDLE);
    region(cmd, {0, 0, outputExtent.width, outputExtent.height});
}
} // namespace engine::gpu::vk
