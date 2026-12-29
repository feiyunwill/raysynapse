// SPDX-License-Identifier: MIT
// Functional profiler checks only. No timing threshold or performance claims.
#include "context.hpp"
#include "test-scene.hpp"
#include "../../render/profile.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;

struct Clock {
    std::string adapter;
    bool supported;
};

Clock probe(const gpu::Config& config) {
    gpu::vk::Context context(config);
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(context.physical, &count, families.data());
    const auto bits = families.at(context.family).timestampValidBits;
    const auto tick = context.properties.limits.timestampPeriod;
    std::printf("Vulkan on %s, queue %u, %u timestamp bits, %.9g ns per tick\n",
                context.properties.deviceName, context.family, bits, double(tick));
    return {context.properties.deviceName, bits && bits <= 64 && std::isfinite(tick) && tick > 0};
}

void check(const Clock& clock, std::string_view adapter, const auto& draw,
           std::initializer_list<std::string_view> expected, bool countCamera) {
    if (clock.adapter != adapter)
        throw std::runtime_error("Vulkan selected a different adapter after probing timestamps");
    render::Profiler profiler;
    draw(); // Warm camera, profiler off.
    for (unsigned session = 0; session < 2; ++session) {
        profiler.start();
        profiler.frame();
        draw();
        profiler.frame();
        draw(); // Collect the first submission on the next recording.
        const auto frame = profiler.latest();
        const auto rows = profiler.rows(render::ProfileTrack::graphics);
        if (!frame || bool(frame->gpu) != clock.supported || rows.empty() == clock.supported)
            throw std::runtime_error("Vulkan profiler results do not match queue timestamp support");
        if (clock.supported) {
            double sum = 0;
            for (const auto& row : rows) {
                if (!std::isfinite(row.ms) || row.ms < 0 || row.calls != 1)
                    throw std::runtime_error("Invalid Vulkan pass duration or stale profiling ticket");
                sum += row.ms;
            }
            if (!(sum > 0) || std::abs(sum - *frame->gpu) > 1e-6 || rows.size() != expected.size())
                throw std::runtime_error("Vulkan pass totals do not match the recorded frame");
            for (const auto name : expected)
                if (std::ranges::find(rows, name, &render::ProfileRow::name) == rows.end())
                    throw std::runtime_error("Missing Vulkan pass " + std::string(name));
        }
        if (countCamera) {
            const auto stats = profiler.counters();
            const auto verify = [&](std::string_view name, double value) {
                const auto at = std::ranges::find(stats, name, &render::ProfileCount::name);
                if (at == stats.end() || at->value != value)
                    throw std::runtime_error("Incorrect Vulkan profiler counter " + std::string(name));
            };
            verify("Draws", 2);
            verify("Triangles", 4);
            verify("Objects", 2);
        }
        profiler.stop(); // The second submission must not leak into the next recording.
    }
    draw(); // Turning profiling off keeps the same camera counts.
}
} // namespace

int main(int argc, char** argv) try {
    const auto config = gpu::test::captureConfig(argc, argv);
    const auto clock = probe(config);
    const auto view = gpu::test::camera(config);
    auto scene = gpu::test::receiverAndBlocker();
    scene.materials[1].blend = true;
    scene.materials[1].base.a = .5f;
    {
        gpu::Device device(scene, config);
        render::Renderer<> renderer(scene);
        const auto draw = [&] { device.render(renderer.prepare(view)); };
        check(clock, device.adapter(), draw, {"Forward"}, false);
    }
    gpu::Pipeline pipeline(scene, config, {.shadowResolution = 128, .photometric = true});
    const gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    const gpu::FrameStats::Pass pass{.instances = 1, .calls = 1, .triangles = 2, .binds = 1};
    const gpu::FrameStats::Totals expected{
        .views = 1, .pixels = config.width * config.height, .opaque = pass, .transparent = pass};
    gpu::FrameStats::Totals stats;
    const auto direct = [&] {
        pipeline.draw(view, {}, effects, render::ScenePolicy{}, nullptr, &stats);
        if (stats != expected)
            throw std::runtime_error("Incorrect Vulkan direct camera counts");
    };
    check(clock, pipeline.adapter(), direct, {"Reflective shadow map", "Opaque", "Transparent", "Resolve"},
          true);
    const gpu::RenderTarget feed{config.width, config.height};
    pipeline.setTargets({&feed, 1});
    const auto compose = [&] {
        pipeline.renderTo(0, view, {}, effects, render::ScenePolicy{}, &stats);
        pipeline.present({});
        if (stats != expected)
            throw std::runtime_error("Incorrect Vulkan target camera counts");
    };
    check(clock, pipeline.adapter(), compose,
          {"Reflective shadow map", "Opaque", "Transparent", "Resolve", "Clear"}, true);
    std::printf("Forward, camera and composition counters passed. %s\n",
                clock.supported ? "Pass timestamps recorded." : "GPU clock unavailable. CPU counters only.");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Vulkan profiler check failed. %s\n", error.what());
    return 1;
}
