// SPDX-License-Identifier: MIT
// The same receiver is lit by maps, optional ray shadows and their fallback.
#include "test-scene.hpp"
#include <cstdio>
#include <string>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace fs = std::filesystem;

struct Casters : render::ScenePolicy {
    void configure(unsigned id, const render::Material&, render::DrawStyle& style) const {
        style.castsShadow = id == 1;
        style.moves = id == 1;
    }
};

void check(const gpu::Config& config, const fs::path& output, unsigned samples, bool combined) {
    auto scene = gpu::test::receiverAndBlocker();
    auto& card = scene.nodes[1].local;
    card[0] = {.18f, 0, 0, 0};
    card[1] = {0, .27f, 0, 0};
    scene.updateWorld();
    Casters casters;
    auto view = gpu::test::camera(config);
    const gpu::Lighting light{.ambient = glm::vec3(.08f), .direction = {1, .25f, 1}};
    gpu::Effects effects{.extent = 3, .indirect = 0, .reflections = 0};
    const auto options = render::shadows::Options::sun(1, 5);
    const auto prefix = "ray-shadow-" + std::to_string(samples) + (combined ? "-light-" : "-");
    gpu::Quality quality{.shadowResolution = 128,
                         .sceneSamples = samples,
                         .photometric = true,
                         .reversedDepth = samples == 4,
                         .shadowPages = 1,
                         .pageSize = 256,
                         .virtualGeometry = 0,
                         .occlusionCulling = false,
                         .sunCache = false};
    effects.rayShadows = {.enabled = true, .lamps = 0, .rays = 8};
    if (combined) {
        // Both views need the solid host caster in the acceleration structure.
        // One reads probes and AO before the ray mask in the light list.
        // The other reads baked vertices in a tinted host camera program.
        quality.shaders = {"ray_surface"};
        scene.materials[1].shader = 0;
        quality.ambientOcclusion = true;
        effects.ambientOcclusion.enabled = true;
        if (samples == 1) {
            quality.diffuseGrid = true;
            quality.diffuseDraws = 8;
            effects.indirect = 1;
            effects.diffuseLight = gpu::DiffuseLight::probes;
        } else {
            quality.bakedLight = true;
            scene.materials[0].shader = 0;
            scene.baked.assign(scene.vertices.size(), render::bakeLight(glm::vec3(.02f), 1.f));
        }
    } else {
        gpu::Pipeline map(scene, config, quality);
        map.setShadowPages(options);
        try {
            map.draw(view, light, effects, casters);
            throw std::runtime_error("Unreserved ray shadows accepted");
        } catch (const std::invalid_argument& error) {
            if (!std::string_view(error.what()).contains("Quality::rayShadows"))
                throw;
        }
        effects.rayShadows.enabled = false;
        map.draw(view, light, effects, casters);
        map.capture(output / (prefix + "fallback.png"));
        effects.rayShadows.enabled = true;
    }

    quality.rayShadows = true;
    gpu::Pipeline pipeline(scene, config, quality);
    pipeline.setShadowPages(options);
    std::printf("Ray shadows %ux on %s\n", samples, pipeline.adapter().c_str());
    const auto save = [&](const char* name) { pipeline.capture(output / (prefix + name + ".png")); };
    const auto draw = [&](const char* name, bool trace) {
        scene.updateWorld();
        pipeline.draw(view, light, effects, casters);
        // The visibility trees may come online over a bounded number of views.
        if (trace)
            for (unsigned i = 0; i < 8 && !pipeline.rayShadows().drawn; ++i)
                pipeline.draw(view, light, effects, casters);
        const auto result = pipeline.rayShadows();
        std::printf("%s drawn %d lamps %u triangles %llu bytes %llu %s\n", name, int(result.drawn),
                    result.lamps, static_cast<unsigned long long>(result.triangles),
                    static_cast<unsigned long long>(result.bytes), std::string(result.reason).c_str());
        if (result.drawn != trace ||
            (pipeline.shadowTechnique() == gpu::ShadowTechnique::rayTraced) != trace || pipeline.tracing() ||
            result.lamps || (trace && (result.triangles != 2 || !result.bytes)) ||
            result.reason.empty() != (trace || !effects.rayShadows.enabled))
            throw std::runtime_error(std::string("Unexpected ray shadow state for ") + name);
        if (combined) {
            const bool points = effects.lightPoints == gpu::LightPoints::automatic;
            const auto technique = samples == 1 ? gpu::DiffuseTechnique::probes : gpu::DiffuseTechnique::off;
            if (pipeline.lightPoints() != gpu::LightPointState{points && samples == 1, points} ||
                pipeline.diffuseLight() != technique || pipeline.diffuseLimited())
                throw std::runtime_error(prefix + name + " lost light points or diffuse lighting");
        }
        save(name);
    };
    effects.shadows = false;
    draw("off", false);
    effects.shadows = true;
    effects.rayShadows.enabled = false;
    draw("maps", false);
    effects.rayShadows.enabled = true;
    if (config.softwareAdapter) {
        draw("unsupported", false);
        return;
    }
    draw("on", true);
    if (combined) {
        effects.lightPoints = gpu::LightPoints::everyPixel;
        draw("pixel", true);
        return;
    }
    draw("held", true);
    effects.rayShadows.rays = 0;
    try {
        pipeline.draw(view, light, effects, casters);
        throw std::runtime_error("Invalid ray count accepted");
    } catch (const std::invalid_argument&) {
        save("rejected");
    }
    effects.rayShadows.rays = 64;
    draw("reference", true);
    effects.rayShadows.rays = 8;
    card[3].x = -.4f;
    draw("moved", true);
    card[3].x = .4f;
    draw("restored", true);
    const auto resize = [&](unsigned width, unsigned height) {
        pipeline.resize(width, height);
        view.width = width;
        view.height = height;
        view.camera.aspect = float(width) / float(height);
    };
    resize(307, 209);
    draw("resized", true);
    resize(config.width, config.height);
    draw("recovered", true);
    effects.rayShadows.enabled = false;
    draw("disabled", false);
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    for (unsigned samples : {1u, 4u}) {
        check(config, argv[2], samples, false);
        check(config, argv[2], samples, true);
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Ray shadow test failed. %s\n", error.what());
    return 1;
}
