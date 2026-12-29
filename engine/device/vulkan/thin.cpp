// SPDX-License-Identifier: MIT
#include "thin.hpp"

#include <algorithm>
#include <stdexcept>

namespace engine::gpu::vk {
ThinGeometry::ThinGeometry(Context& context, const render::Scene& source, const Quality& quality)
    : scene(source) {
    if (!draws.prepare(scene, quality))
        return;
    enabled = std::ranges::find(draws.enabled, 1) != draws.enabled.end();
    if (!enabled)
        return;
    if (!context.features.independentBlend)
        throw std::invalid_argument("Scene::thin requires Vulkan independentBlend for colour and motion");

    std::vector<render::ThinFeature> packed;
    const auto stream = detail::ThinDraws::upload(scene, quality, packed);
    widths = Buffer(context, stream.size_bytes(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    widths.write(stream.data(), stream.size_bytes());
    const auto split = draws.splitIndices(scene);
    if (!split.empty()) {
        const auto bytes = std::span(split).size_bytes();
        indices = Buffer(context, bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        indices.write(split.data(), bytes);
    }
}

ThinForeground::ThinForeground(Context& ctx, VkDescriptorSetLayout sceneLayout, VkDescriptorSet sceneSet,
                               std::span<const Slot> sceneSlots, VkDescriptorSetLayout resolveLayout,
                               std::span<const Slot> resolveSlots)
    : constants(ctx, sizeof(detail::Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
    const auto d = ctx.device;
    const auto count = uint32_t(sceneSlots.size() + resolveSlots.size());
    constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    descriptors = descriptorPool(d, 2,
                                 {{uniform, 2},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count},
                                  {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, count},
                                  {VK_DESCRIPTOR_TYPE_SAMPLER, count}});
    scene = allocate(d, descriptors, sceneLayout);
    resolve = allocate(d, descriptors, resolveLayout);
    bindBuffer(d, scene, 0, uniform, constants);
    bindBuffer(d, resolve, 0, uniform, constants);
    const auto copy = [&](const Slot& slot, VkDescriptorSet src, VkDescriptorSet dst) {
        VkCopyDescriptorSet item{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
        item.srcSet = src;
        item.dstSet = dst;
        item.srcBinding = item.dstBinding = slot.binding;
        item.descriptorCount = 1;
        copies.push_back(item);
    };
    for (const auto& slot : sceneSlots)
        if (slot.binding)
            copy(slot, sceneSet, scene);
    resolveStart = copies.size();
    for (const auto& slot : resolveSlots)
        if (slot.binding && slot.binding != 3)
            copy(slot, VK_NULL_HANDLE, resolve);
}

void ThinForeground::prepare(VkDevice d, const detail::Constants& base, VkExtent2D display, bool split,
                             VkDescriptorSet sceneSet, VkDescriptorSet source, VkImageView result) {
    auto frame = base;
    frame.finishBloom.w += 4.f;
    frame.reserved[2].z = float(display.width);
    frame.reserved[2].w = float(display.height);
    frame.reserved[3].w = split ? -1.f : -2.f;
    frame.spare[0].x = 0;
    constants.write(&frame, sizeof(frame));
    for (size_t i = 0; i < resolveStart; ++i)
        copies[i].srcSet = sceneSet;
    for (auto i = resolveStart; i < copies.size(); ++i)
        copies[i].srcSet = source;
    vkUpdateDescriptorSets(d, 0, nullptr, uint32_t(copies.size()), copies.data());
    bindTexture(d, resolve, 3, result);
}

void ThinPass::prepare(MaterialShaders& load, Graphics scene, VkPipelineLayout resolve, VkRenderPass overlay,
                       bool reconstructs) {
    const auto device = load.context.device;
    const auto& quality = load.quality;
    const auto vs = load(quality.bakedLight              ? "baked-physical-thin-vs"
                         : quality.differentialMotion    ? "physical-thin-motion-vs"
                         : quality.directionalRefinement ? "physical-thin-pages-vs"
                                                         : "physical-thin-vs");
    scene.vs = vs;
    scene.thin = true;
    scene.splitCoverage = scene.samples == VK_SAMPLE_COUNT_1_BIT &&
                          (quality.temporalScale != TemporalScale::off || quality.upscale);
    sides.stock.build(load, scene);
    if (!reconstructs)
        return;

    const auto fullscreen = load("resolve-vs");
    const auto compositeProgram = [&](VkRenderPass pass, std::string prefix) {
        const auto ps = load(prefix + (scene.samples == VK_SAMPLE_COUNT_4_BIT ? "4" : "1"));
        return graphics(load.context, {.pass = pass,
                                 .layout = resolve,
                                 .vs = fullscreen,
                                 .ps = ps,
                                 .mesh = false,
                                 .twoSided = true,
                                 .depth = false});
    };
    display = compositeProgram(overlay, "thin-");
    if (quality.outputPass) {
        linearPass = overlayPass(device, hdr);
        linear = compositeProgram(linearPass, "thin-linear-");
    }
}

void ThinPass::composite(VkCommandBuffer cmd, VkPipelineLayout resolve, VkDescriptorSet source,
                         bool mapped) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mapped ? linear : display);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resolve, 0, 1, &source, 0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}
} // namespace engine::gpu::vk
