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

MaterialShaders::Shader MaterialShaders::operator()(const std::string& name) {
    if (!quality.fixedMaterials)
        return {.local = shader(context.device, directory / (name + ".spv"))};
    if (const auto found = names.find(name); found != names.end())
        return {.retained = found->second};
    auto module = std::make_shared<Module>(shader(context.device, directory / (name + ".spv")));
    const auto handle = module->value;
    modules.emplace(handle, std::move(module));
    names.emplace(name, handle);
    return {.retained = handle};
}

void MaterialPass::Sides::build(const MaterialShaders& stages, Graphics pass) {
    if (stages.quality.fixedMaterials) {
        // Never borrow a stack-local module, a material or its descriptor set.
        // Render passes and pipeline layouts belong to the enclosing pass.
        pending = std::make_unique<Recipe>(
            Recipe{stages.context, pass, stages.keep(pass.vs), stages.keep(pass.ps)});
        return;
    }
    ready[0] = graphics(stages.context, pass);
    pass.twoSided = true;
    ready[1] = graphics(stages.context, pass);
}

VkPipeline MaterialPass::Sides::get(bool both) const {
    auto& program = ready[both];
    if (!program.value) {
        if (!pending)
            throw std::logic_error("No Vulkan program for the selected material pass");
        auto pass = pending->pass;
        pass.twoSided = both;
        // A failed creation keeps its recipe for the next draw. An already
        // submitted sibling pipeline is never replaced by a material edit.
        program = graphics(pending->context, pass);
        if (ready[!both].value)
            pending.reset();
    }
    return program;
}

// Stock, host and clustered surfaces all read the same light list. Use
// the same prefix order as the camera recipes in stage.cmake.
detail::CameraVariant MaterialPass::camera(const Quality& quality, bool rays) {
    return {quality.weather   ? "weather-"
            : quality.openSky ? "sky-"
                              : "",
            rays,
            quality.bakedLight                                 ? "baked-"
            : quality.diffuseGrid && !quality.indirectSurfaces ? "grid-"
                                                               : ""};
}

std::string MaterialPass::lobeCamera(const std::string& air, const std::string& prefix, bool packed,
                                     bool pages) {
    return air + prefix + (packed ? "lobes-packed-" : "lobes-") + (pages ? "center-pages-ps" : "scene-ps");
}
bool MaterialPass::usesLobes(const render::Material& material) const {
    const auto index = size_t(material.shader + 1);
    return material.lobes.active() && index < lobes.size() && lobes[index].independent.available();
}

void MaterialPass::build(MaterialShaders& load, Graphics g, const char* stage, const std::string& fragment,
                         VkPipelineLayout mapsLayout) {
    const auto& quality = load.quality;
    const auto& directory = load.directory;
    stock.build(load, g);
    dynamicDepthWrite = g.dynamicDepthWrite;
    stockDepthOnly = g.depthOnly && g.ps == VK_NULL_HANDLE;
    const bool caster = fragment == "page-ps" || fragment == "light-ps";
    std::string variant;
    if (g.upscale)
        variant = g.blended ? "upscale-camera-blend-" : "upscale-camera-";
    if (!caster && !g.depthOnly)
        variant += camera(quality, g.rayShadows).name({});
    if (quality.lobes && !g.depthOnly && !caster && mapsLayout) {
        lobeLayout = mapsLayout;
        lobes.resize(1 + quality.shaders.size());
    } else if (quality.lobes && caster) {
        lobes.resize(1);
        auto shadow = g;
        const auto ps = load("lobes-" + fragment);
        shadow.ps = ps;
        lobes.front().independent.build(load, shadow);
    }
    const auto withMaps = [&](size_t slot, Graphics base, const std::string& prefix) {
        base.layout = lobeLayout;
        const auto pixel = [&](bool packed) {
            return load(lobeCamera(variant, prefix, packed, quality.shadowPages != 0));
        };
        auto& choices = lobes.at(slot);
        const auto separate = pixel(false);
        base.ps = separate;
        choices.independent.build(load, base);
        const auto combined = pixel(true);
        base.ps = combined;
        choices.packed.build(load, base);
    };
    if (lobeLayout)
        withMaps(0, g, "");
    hosts.reserve(quality.shaders.size());
    for (const auto& name : quality.shaders) {
        auto host = g;
        MaterialShaders::Shader vertex;
        if (detail::movesVertices(directory, name)) {
            const auto prefix = host.bakedLight ? "baked-" : "";
            vertex = load(prefix + detail::materialVertexProgram(name, stage));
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
        const auto ps = load(variant + "material-" + name + "-" + pixel);
        host.ps = ps;
        hosts.emplace_back().build(load, host);
    }
}

const MaterialPass::Sides& MaterialPass::select(const render::Material& m, bool lobed, bool packed) const {
    if (!lobed)
        return m.shader < 0 ? stock : hosts.at(size_t(m.shader));
    const auto& choices = lobes.at(size_t(m.shader + 1));
    return packed && lobeLayout ? choices.packed : choices.independent;
}

void MaterialPass::warm(const render::Scene& scene, bool packed, bool blend, bool captured) const {
    // Match the browser's startup set. A placeholder triangle reveals
    // nothing about the shader or sidedness of the model coming later.
    bool known = false;
    for (const auto& draw : scene.draws) {
        if (draw.indexCount == 3) {
            const auto corner = [&](unsigned i) {
                return scene.vertices.at(scene.indices.at(draw.firstIndex + i)).position;
            };
            if (corner(0) == corner(1) && corner(0) == corner(2))
                continue;
        }
        known = true;
        const auto& m = scene.materials.at(draw.material);
        if (m.blend == blend || captured)
            (void)select(m, usesLobes(m), packed).get(m.doubleSided);
    }
    if (known)
        return;
    // An empty scene gives no hint, so prepare both sides up front.
    const auto both = [](const Sides& sides) {
        if (sides.available()) {
            (void)sides.get(false);
            (void)sides.get(true);
        }
    };
    both(stock);
    for (const auto& host : hosts)
        both(host);
    for (const auto& mapped : lobes) {
        both(mapped.independent);
        both(mapped.packed);
    }
}

void MaterialPass::bind(VkCommandBuffer cmd, VkPipelineLayout layout, const Geometry& geometry,
                        unsigned material, bool enableLobes) const {
    DrawBindings fresh;
    bind(cmd, layout, geometry, material, enableLobes, fresh);
}

void MaterialPass::bind(VkCommandBuffer cmd, VkPipelineLayout layout, const Geometry& geometry,
                        unsigned material, bool enableLobes, DrawBindings& bound, bool prepassed) const {
    const auto& live = geometry.source.materials.at(material);
    const int id = live.shader;
    const bool lobed = enableLobes && usesLobes(live);
    const auto& sides = select(live, lobed, lobed && lobeLayout && geometry.lobes->packed);
    // A static pipeline invalidates dynamic state. Restore it on every camera bind,
    // including thin remainders and draws held back until after the scene copy.
    const bool changed = bound.bindPipeline(cmd, sides.get(live.doubleSided));
#ifdef VK_EXT_extended_dynamic_state
    if (changed && dynamicDepthWrite)
        geometry.owner.setDepthWrite(cmd, prepassed ? VK_FALSE : VK_TRUE);
#else
    (void)changed;
    (void)prepassed;
#endif
    if (lobed) {
        if (lobeLayout)
            bound.bindSet2(cmd, lobeLayout, geometry.lobes->sets.at(material));
        return;
    }
    if (id >= 0 && geometry.terrain) {
        const auto group = geometry.terrain->set(material);
        bound.bindSet2(cmd, layout, group);
    } else if (id >= 0 && geometry.pictures)
        bound.bindSet2(cmd, layout, geometry.pictures->set);
}
} // namespace engine::gpu::vk
