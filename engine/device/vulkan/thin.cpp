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

void ThinPass::prepare(VkDevice device, const std::filesystem::path& directory, const Quality& quality,
                       Graphics scene, VkPipelineLayout resolve, VkRenderPass overlay, bool reconstructs) {
    const auto load = [&](const std::string& name) { return shader(device, directory / (name + ".spv")); };
    const auto vs = load(quality.bakedLight              ? "baked-physical-thin-vs"
                         : quality.differentialMotion    ? "physical-thin-motion-vs"
                         : quality.directionalRefinement ? "physical-thin-pages-vs"
                                                         : "physical-thin-vs");
    scene.vs = vs;
    scene.thin = true;
    scene.splitCoverage =
        scene.samples == VK_SAMPLE_COUNT_1_BIT && quality.temporalScale != TemporalScale::off;
    sides[0] = graphics(device, scene);
    scene.twoSided = true;
    sides[1] = graphics(device, scene);
    if (!reconstructs)
        return;

    const auto fullscreen = load("resolve-vs");
    const auto compositeProgram = [&](VkRenderPass pass, std::string prefix) {
        const auto ps = load(prefix + (scene.samples == VK_SAMPLE_COUNT_4_BIT ? "4" : "1"));
        return graphics(device, {.pass = pass,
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
