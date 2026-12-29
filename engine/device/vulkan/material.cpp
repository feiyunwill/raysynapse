// SPDX-License-Identifier: MIT
#include "material.hpp"
#include "geometry.hpp"
#include "lobes.hpp"

namespace engine::gpu::vk {
Layout materialLayout(VkDevice device, VkDescriptorSetLayout frame, const Geometry& geometry) {
    if (geometry.terrain)
        return pipelineLayout(device, {frame, geometry.materials, geometry.terrain->layout});
    return geometry.pictures ? pipelineLayout(device, {frame, geometry.materials, geometry.pictures->layout})
                             : pipelineLayout(device, {frame, geometry.materials});
}

std::string MaterialPass::lobeCamera(const std::string& air, const std::string& prefix, bool packed,
                                     bool pages) {
    return air + prefix + (packed ? "lobes-packed-" : "lobes-") + (pages ? "center-pages-ps" : "scene-ps");
}
bool MaterialPass::usesLobes(const render::Material& material) const {
    const auto index = size_t(material.shader + 1);
    return material.lobes.active() && index < lobes.size() && lobes[index].independent[0];
}

void MaterialPass::build(VkDevice d, Graphics g, const Quality& quality,
                         const std::filesystem::path& directory, const char* stage,
                         const std::string& fragment, VkPipelineLayout mapsLayout) {
    const auto buildSides = [d](Sides& sides, Graphics pass) {
        sides[0] = graphics(d, pass);
        pass.twoSided = true;
        sides[1] = graphics(d, pass);
    };
    buildSides(stock, g);
    const bool caster = fragment == "page-ps" || fragment == "light-ps";
    const std::string air = g.upscale ? (g.blended ? "upscale-camera-blend-" : "upscale-camera-")
                            : caster || g.depthOnly ? ""
                            : quality.weather     ? "weather-"
                            : quality.openSky     ? "sky-"
                                                  : "";
    if (quality.lobes && !g.depthOnly && !caster && mapsLayout) {
        lobeLayout = mapsLayout;
        lobes.resize(1 + quality.shaders.size());
    } else if (quality.lobes && caster) {
        lobes.resize(1);
        auto shadow = g;
        const auto ps = shader(d, directory / ("lobes-" + fragment + ".spv"));
        shadow.ps = ps;
        buildSides(lobes.front().independent, shadow);
    }
    const auto withMaps = [&](size_t slot, Graphics base, const std::string& prefix) {
        base.layout = lobeLayout;
        const auto pixel = [&](bool packed) {
            return shader(d,
                          directory / (lobeCamera(air, prefix, packed, quality.shadowPages != 0) + ".spv"));
        };
        auto& choices = lobes.at(slot);
        const auto separate = pixel(false);
        base.ps = separate;
        buildSides(choices.independent, base);
        const auto combined = pixel(true);
        base.ps = combined;
        buildSides(choices.packed, base);
    };
    if (lobeLayout)
        withMaps(0, g, "");
    hosts.reserve(quality.shaders.size());
    for (const auto& name : quality.shaders) {
        auto host = g;
        Module vertex;
        if (detail::movesVertices(directory, name)) {
            const auto prefix = host.bakedLight ? "baked-" : "";
            vertex = shader(d, directory / (prefix + detail::materialVertexProgram(name, stage) + ".spv"));
            host.vs = vertex;
        }
        if (lobeLayout && std::filesystem::exists(directory / ("material-" + name + "-lobes-scene-ps.spv")))
            withMaps(1 + hosts.size(), host, "material-" + name + "-");
        // Draws that read the scene are held out of the depth prepass.
        if (g.depthOnly && !caster &&
            std::filesystem::exists(directory / ("material-" + name + "-behind.txt"))) {
            hosts.emplace_back();
            continue;
        }
        // The terrain shader contributes its depth to occlusion without darkening its layers.
        auto pixel = fragment;
        if (name == terrainLayersShader && pixel.starts_with("occlusion-"))
            pixel.erase(0, 10);
        const auto ps = shader(d, directory / (air + "material-" + name + "-" + pixel + ".spv"));
        host.ps = ps;
        buildSides(hosts.emplace_back(), host);
    }
}

void MaterialPass::bind(VkCommandBuffer cmd, VkPipelineLayout layout, const Geometry& geometry,
                        unsigned material, bool enableLobes) const {
    const auto& live = geometry.source.materials.at(material);
    const int id = live.shader;
    if (enableLobes && usesLobes(live)) {
        const auto& choices = lobes[size_t(id + 1)];
        const auto& sides = lobeLayout && geometry.lobes->packed ? choices.packed : choices.independent;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sides[live.doubleSided]);
        if (lobeLayout)
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lobeLayout, 2, 1,
                                    &geometry.lobes->sets.at(material), 0, nullptr);
        return;
    }
    const auto& programs = id < 0 ? stock : hosts.at(size_t(id));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, programs[live.doubleSided]);
    if (id >= 0 && geometry.terrain) {
        const auto group = geometry.terrain->set(material);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &group, 0, nullptr);
    } else if (id >= 0 && geometry.pictures)
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &geometry.pictures->set,
                                0, nullptr);
}
} // namespace engine::gpu::vk
