// SPDX-License-Identifier: MIT
// Exercise public Pipeline state changes on a private offscreen device.
#include "test-scene.hpp"
#include <cmath>
#include <array>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {
namespace render = engine::render;
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class Error, class F> void reject(F&& attempt, const char* message) {
    try {
        attempt();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

render::Scene triangle() {
    render::Scene scene;
    scene.vertices = {
        {{-1.42f, -.75f, 0}, {0, 0, 1}, {0, 1}, {1, 0, 0, 1}, glm::vec4(1)},
        {{-.08f, -.75f, 0}, {0, 0, 1}, {1, 1}, {1, 0, 0, 1}, glm::vec4(1)},
        {{-.75f, .85f, 0}, {0, 0, 1}, {.5f, 0}, {1, 0, 0, 1}, glm::vec4(1)},
    };
    scene.indices = {0, 1, 2};
    scene.textures = {{"white", 1, 1, 1, render::Format::srgb8, {255, 255, 255, 255}}};
    scene.materials = {{.name = "paper", .albedo = 0, .unlit = true}};
    scene.nodes = {{"triangle"}};
    scene.draws = {{0, 0, 0, 3, {-1.42f, -.75f, 0}, {-.08f, .85f, 0}}};
    scene.updateWorld();
    return scene;
}

render::ViewInput view(unsigned width = 288, unsigned height = 192) {
    return {
        .camera = {{0, 0, 3}, {0, 0, -1}, 2 * std::atan(.5f), float(width) / float(height), .1f, 10},
        .width = width,
        .height = height,
    };
}
const gpu::Lighting light{.clear = {0, 0, 0, 1}};
const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};

void draw(gpu::Pipeline& pipeline, const fs::path& output, const char* name) {
    pipeline.draw(view(), light, effects);
    pipeline.capture(output / (std::string("state-") + name + ".png"));
}

std::uint64_t measured(const gpu::Pipeline& pipeline) {
    const auto report = pipeline.memory();
    require(report.tracked && report.bytes && report.peak >= report.bytes, "Invalid graphics memory totals");
    std::uint64_t sum = 0;
    bool image = false, buffer = false;
    for (const auto& use : report.uses) {
        require(!use.name.empty() && use.count && use.peak >= use.bytes, "Invalid graphics memory entry");
        sum += use.bytes;
        image |= use.kind == render::MemoryKind::texture && use.bytes;
        buffer |= use.kind == render::MemoryKind::buffer && use.bytes;
    }
    require(image && buffer && sum == report.bytes,
            "Missing textures, buffers or bytes in graphics memory report");
    std::printf("Tracked %llu bytes, peak %llu\n", static_cast<unsigned long long>(sum),
                static_cast<unsigned long long>(report.peak));
    return sum;
}

void editAndLose(render::Scene& scene, const gpu::Config& config, const fs::path& output) {
    gpu::Pipeline pipeline(scene, config, {.shadowResolution = 128, .photometric = true});
    std::printf("State on %s\n", pipeline.adapter().c_str());
    if (const auto room = pipeline.localMemoryHeadroom())
        std::printf("Local heap headroom %llu bytes\n", static_cast<unsigned long long>(*room));
    else
        std::puts("No local heap budget reported");
    draw(pipeline, output, "initial");
    const render::SceneEdit::Range invalid{1, 1};
    reject<std::invalid_argument>(
        [&] {
            (void)pipeline.edit({.draws = {&invalid, 1}});
        },
        "Accepted a missing draw");
    // Rewrite the vertices, leaving the node transform unchanged.
    for (auto& vertex : scene.vertices)
        vertex.position.x += 1.5f;
    scene.draws[0].minimum.x += 1.5f;
    scene.draws[0].maximum.x += 1.5f;
    const render::SceneEdit::Range vertices{0, 3}, draws{0, 1};
    const auto storage = pipeline.edit({.vertices = {&vertices, 1}, .draws = {&draws, 1}});
    require(storage.uploaded && storage.reserved, "Scene edit reported no geometry upload");
    draw(pipeline, output, "edited");
    const auto before = measured(pipeline);

    // Under the pixel limit, but two single-sample HDR views and their
    // histories exceed the shared 768 MiB attachment budget.
    const std::array<gpu::RenderTarget, 2> oversized{{{3328, 3328}, {3328, 3328}}};
    reject<std::length_error>([&] { pipeline.setTargets(oversized); }, "Accepted excess HDR storage");
    require(measured(pipeline) == before, "Refused targets changed live storage");
    const gpu::RenderTarget feed{144, 96};
    pipeline.setTargets({&feed, 1});
    require(pipeline.targetStorage(0) && !pipeline.targetStorage(1) && measured(pipeline) > before,
            "Offscreen target did not allocate tracked images");
    gpu::Hud hud;
    hud.target(0, {8, 8, 144, 96});
    hud.rect({8, 128, 64, 32}, {.2f, .4f, .6f, 1});
    pipeline.setHud(hud);
    reject<std::logic_error>([&] { pipeline.draw(view(), light, effects); },
                             "Displayed a feed before its first draw");
    pipeline.renderTo(0, view(feed.width, feed.height), light, effects);
    reject<std::invalid_argument>([&] { pipeline.draw(view(287, 192), light, effects); },
                                  "Accepted the wrong window size");
    pipeline.capture(output / "state-rejected.png");
    draw(pipeline, output, "hud");
    draw(pipeline, output, "retained");
    pipeline.setHud({});
    pipeline.setTargets({});
    require(!pipeline.targetStorage(0), "Forgotten target still charged");
    draw(pipeline, output, "restored");

    require(!pipeline.lost(), "Device lost before simulation");
    pipeline.loseDevice();
    for (unsigned i = 0; i != 2; ++i) {
        try {
            pipeline.draw(view(), light, effects);
            throw std::runtime_error("Draw succeeded on a lost device");
        } catch (const gpu::DeviceLost& exception) {
            const auto report = pipeline.lost();
            require(report && !report->reason.empty() && report->adapter == pipeline.adapter() &&
                        report->reason == exception.report().reason,
                    "Device loss missing from diagnostics");
            if (!i)
                std::printf("Forced loss %s\n", report->reason.c_str());
        }
    }
}

void recreate(render::Scene& scene, const gpu::Config& config, const fs::path& output) {
    const gpu::RasterProfile single{1, 128}, multi{4, 256};
    gpu::Pipeline pipeline(
        scene, config,
        {.shadowResolution = single.shadowResolution, .photometric = true, .alternateRaster = multi});
    require(!pipeline.lost() && pipeline.rasterProfile() == single,
            "Recreation did not restore the primary profile");
    draw(pipeline, output, "recreated");
    require(!pipeline.selectRaster({4, 512}) && pipeline.rasterProfile() == single,
            "Selected an unprepared profile");
    require(pipeline.selectRaster(multi) && pipeline.rasterProfile() == multi, "Could not switch to 4x");
    draw(pipeline, output, "msaa");
    require(pipeline.selectRaster(single) && pipeline.rasterProfile() == single,
            "Could not switch back to 1x");
    draw(pipeline, output, "single");
}

#ifdef ENGINE_MATERIAL_MAPS
void versions(render::Scene& scene, const gpu::Config& config, const fs::path& output) {
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128, .photometric = true, .materialMaps = true});
    gpu::MaterialMapVersion version;
    {
        const render::Texture green{"green", 1, 1, 1, render::Format::srgb8, {0, 255, 0, 255}};
        const gpu::MaterialMap map{0, gpu::Channel::albedo, &green};
        version = pipeline.cacheMaterialMaps({&map, 1});
    }
    draw(pipeline, output, "green");
    require(pipeline.selectMaterialMaps(version, false), "Could not switch to initial bindings");
    draw(pipeline, output, "disabled");
    require(pipeline.selectMaterialMaps(version, true), "Could not switch to cached maps");
    draw(pipeline, output, "enabled");
    pipeline.setMaterialMaps({});
    require(!pipeline.selectMaterialMaps(version, true), "Reactivated stale material bindings");
    draw(pipeline, output, "reset");
}
#endif
} // namespace

int main(int argc, char** argv) try {
    auto config = engine::gpu::test::captureConfig(argc, argv);
    config.width = 288;
    config.height = 192;
    config.trackMemory = true;
    auto scene = triangle();
    editAndLose(scene, config, argv[2]);
    recreate(scene, config, argv[2]);
#ifdef ENGINE_MATERIAL_MAPS
    versions(scene, config, argv[2]);
#endif
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Pipeline state test failed. %s\n", error.what());
    return 1;
}
