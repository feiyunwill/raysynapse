// SPDX-License-Identifier: MIT
// A blue ordinary quad, a red square at full detail and a green triangle at a
// coarse cut. A backend that keeps drawing the original mesh fails even when
// both devices take the same fallback.
#include "test-scene.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace clusters = render::clusters;

std::shared_ptr<clusters::Data> panel(bool tinted = true) {
    auto data = std::make_shared<clusters::Data>();
    constexpr glm::vec4 bounds{0, 0, 0, 1.42f};
    data->head = {.origin = glm::vec3(-1),
                  .step = .5f,
                  .roots = 2,
                  .depth = 1,
                  .pages = 1,
                  .clusters = 2,
                  .triangles = 2};
    data->records = {{.bounds = bounds, .sphere = bounds, .error = .05f, .count = clusters::GROUP | 1},
                     {.bounds = bounds,
                      .sphere = bounds,
                      .error = (std::numeric_limits<float>::max)(),
                      .count = clusters::GROUP | 1,
                      .at = 1}};
    data->words.resize(32);
    const auto put = [&](unsigned slot, std::initializer_list<glm::uvec2> points,
                         std::initializer_list<unsigned> triangles, unsigned tint) {
        clusters::Cluster c{.bounds = bounds,
                            .sphere = bounds,
                            .error = slot ? .05f : 0.f,
                            .size = unsigned(triangles.size()) | (unsigned(points.size()) << 16),
                            .corner = unsigned(data->words.size()),
                            .finer = slot ? 0u : clusters::NONE};
        for (auto p : points)
            data->words.insert(data->words.end(), {p.x | (p.y << 21), 2u << 10, 0u, 32767u, 0u, 0u,
                                                   tinted ? tint : 0xffffffffu});
        c.triangle = unsigned(data->words.size());
        data->words.insert(data->words.end(), triangles);
        std::memcpy(data->words.data() + 16 * slot, &c, sizeof(c));
    };
    put(0, {{0, 0}, {4, 0}, {4, 4}, {0, 4}}, {0x020100, 0x030200}, 0xff0000ffu);
    put(1, {{0, 0}, {4, 0}, {2, 4}}, {0x020100}, 0xff00ff00u);
    data->pages = {0, unsigned(data->words.size())};
    clusters::check(*data);
    return data;
}

struct Cut : render::ScenePolicy {
    float error = 1;
    void configure(unsigned, const render::Material&, render::DrawStyle& style) const {
        style.clusters = error > 0 ? 0 : clusters::NONE;
        style.clusterError = error;
    }
};

void check(const gpu::Config& config, const std::filesystem::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.nodes.resize(1);
    scene.nodes[0].local = glm::mat4(1);
    scene.draws.resize(1);
    scene.materials = {{.name = "panel", .base = glm::vec4(1), .unlit = true}};
    for (auto& v : scene.vertices)
        v.color = {0, 0, 1, 1};
    scene.clusters.meshes = {panel()};
    scene.clusters.draws = {0};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .reversedDepth = samples == 4,
                            .shadowPages = 1,
                            .pageSize = 256,
                            .virtualGeometry = 8,
                            .occlusionCulling = false,
                            .sunCache = false});
    pipeline.setSunCascades(1, 5);
    const auto prefix = "clusters-" + std::to_string(samples) + "-";
    std::printf("%s on %s\n", prefix.c_str(), pipeline.adapter().c_str());
    const auto view = gpu::test::camera(config);
    const gpu::Lighting lighting{.clear = {0, 0, 0, 1}};
    const gpu::Effects effects{.feedback = 0, .reflections = 0, .shadows = true};
    const auto draw = [&](const char* name, float error) {
        pipeline.draw(view, lighting, effects, Cut{.error = error});
        pipeline.capture(output / (prefix + name + ".png"));
        const auto g = pipeline.virtualGeometry();
        if (g.technique != gpu::GeometryTechnique::clusters || g.draws != unsigned(error > 0) ||
            !g.capacity || g.failed || g.missing || !g.error.empty())
            throw std::runtime_error(prefix + name + " missing a cluster draw or page. " + g.reason +
                                     g.error);
    };
    draw("fine", 1);
    draw("coarse", 100);
    draw("ordinary", 0);
    scene.nodes[0].local[3].x = .6f;
    scene.updateWorld();
    draw("moved", 1);
    scene.nodes[0].local[3].x = 0;
    scene.updateWorld();
    draw("restored", 1);
    draw("repeat", 1);
    const auto g = pipeline.virtualGeometry();
    if (!g.used || !g.working || !g.clusters || !g.triangles || !pipeline.shadowStats().sunCascades)
        throw std::runtime_error("Missing cluster residency, drawing counters or shadow pages");
}
// An ordinary wall and two clustered surfaces that draw after the opaque
// copy. The full-detail quad and coarse triangle have different silhouettes.
struct Panels : render::ScenePolicy {
    float error = 1;
    void configure(unsigned id, const render::Material&, render::DrawStyle& style) const {
        style.clusters = id ? 0u : clusters::NONE;
        style.clusterError = error;
    }
};
void surfaces(const gpu::Config& config, const std::filesystem::path& output, unsigned samples) {
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials = {{.name = "wall", .base = {0, 0, 1, 1}, .unlit = true},
                       {.name = "pane", .roughness = .05f},
                       {.name = "window", .shader = 0, .parameters = {3, 0, 0, 0}, .displacement = .5f}};
    scene.materials[1].lobes.transmission = 1;
    scene.materials[2].lobes.sheenColour = glm::vec3(.2f);
    if (samples == 4) {
        // Unmatched map widths force independent sampling for this camera.
        scene.textures = {{"white", 1, 1, 1, render::Format::srgb8, {255, 255, 255, 255}},
                          {"wide", 2, 1, 1, render::Format::rgba8, {255, 255, 255, 255, 255, 255, 255, 255}}};
        scene.materials[1].lobes.specularColourMap = 0;
        scene.materials[1].lobes.specularMap = 1;
    }
    glm::mat4 transform(1);
    transform[0][0] = .6f;
    transform[1][1] = .8f;
    transform[3].z = .6f;
    transform[3].x = -.7f;
    scene.nodes[1].local = transform;
    transform[3].x = .7f;
    scene.nodes.push_back({"window", -1, transform});
    scene.draws.push_back({2, 2, 0, 6, {-1, -1, 0}, {1, 1, 0}});
    scene.clusters.meshes = {panel(false)};
    scene.clusters.draws = {clusters::NONE, 0, 0};
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .sceneSamples = samples,
                            .photometric = true,
                            .reversedDepth = samples == 4,
                            .shadowPages = 1,
                            .pageSize = 256,
                            .virtualGeometry = 8,
                            .occlusionCulling = false,
                            .shaders = {"cluster_window"},
                            .lobes = true,
                            .scatterBlur = samples == 1,
                            .sunCache = false});
    pipeline.setSunCascades(1, 5);
    const auto view = gpu::test::camera(config);
    gpu::Lighting light{
        .clear = {0, 0, 0, 1}, .ambient = glm::vec3(0), .direction = {0, 0, 1}, .radiance = glm::vec3(0)};
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = true};
    const auto prefix = "clusters-" + std::to_string(samples) + "-";
    const auto draw = [&](const char* name, float error) {
        scene.updateWorld();
        pipeline.draw(view, light, effects, Panels{.error = error});
        const auto g = pipeline.virtualGeometry();
        if (g.technique != gpu::GeometryTechnique::clusters || g.draws != 2 || g.missing || g.failed ||
            !pipeline.hasLobes() || pipeline.plainLobes())
            throw std::runtime_error(prefix + name + " missing clustered panels or material lobes. " +
                                     g.reason + g.error);
        pipeline.capture(output / (prefix + name + ".png"));
    };
    effects.disableLobes = true;
    draw("opaque", 1);
    effects.disableLobes = false;
    draw("glass", 1);
    draw("triangle", 100);
    scene.materials[0].base = {0, 1, 0, 1};
    scene.materials[2].parameters.w = .5f;
    draw("shift", 1);
    scene.materials[0].base = {0, 0, 1, 1};
    scene.materials[2].parameters.w = 0;
    draw("glass-again", 1);
    if (samples == 1) {
        scene.materials[1].roughness = .8f;
        scene.materials[1].lobes = {.scatter = 1, .scatterDistance = {.075f, .018f, .005f}};
        light.ambient = glm::vec3(.8f);
        light.radiance = glm::vec3(2);
        effects.scatterBlur = false;
        draw("edge", 100);
        effects.scatterBlur = true;
        draw("skin", 100);
        if (pipeline.scatterMode() != gpu::ScatterMode::blur)
            throw std::runtime_error("Missing clustered scattering pass");
    }
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    for (const auto samples : {1u, 4u}) {
        check(config, argv[2], samples);
        surfaces(config, argv[2], samples);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Cluster rendering test failed. %s\n", e.what());
    return 1;
}
