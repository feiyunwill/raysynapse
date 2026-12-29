// SPDX-License-Identifier: MIT
#include "material.hpp"
#include "geometry.hpp"

namespace engine::gpu::vk {
Layout materialLayout(VkDevice device, VkDescriptorSetLayout frame, const Geometry& geometry) {
    return geometry.pictures ? pipelineLayout(device, {frame, geometry.materials, geometry.pictures->layout})
                             : pipelineLayout(device, {frame, geometry.materials});
}

void MaterialPass::build(VkDevice d, Graphics g, const Quality& quality,
                         const std::filesystem::path& directory, const char* stage,
                         const std::string& fragment) {
    const auto buildSides = [d](Sides& sides, Graphics pass) {
        sides[0] = graphics(d, pass);
        pass.twoSided = true;
        sides[1] = graphics(d, pass);
    };
    buildSides(stock, g);
    hosts.reserve(quality.shaders.size());
    for (const auto& name : quality.shaders) {
        auto host = g;
        Module vertex;
        if (detail::movesVertices(directory, name)) {
            const auto prefix = host.bakedLight ? "baked-" : "";
            vertex = shader(d, directory / (prefix + detail::materialVertexProgram(name, stage) + ".spv"));
            host.vs = vertex;
        }
        // A host can discard even on an opaque draw with no material cutoff.
        // Never feed an unshaded host triangle to the depth pyramid.
        const auto ps = shader(d, directory / ("material-" + name + "-" + fragment + ".spv"));
        host.ps = ps;
        buildSides(hosts.emplace_back(), host);
    }
}

void MaterialPass::bind(VkCommandBuffer cmd, VkPipelineLayout layout, const Geometry& geometry,
                        unsigned material) const {
    const auto& live = geometry.source.materials.at(material);
    const int id = live.shader;
    const auto& programs = id < 0 ? stock : hosts.at(size_t(id));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, programs[live.doubleSided]);
    if (id >= 0 && geometry.pictures)
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &geometry.pictures->set,
                                0, nullptr);
}
} // namespace engine::gpu::vk
