// SPDX-License-Identifier: MIT
// Compare automatic exposure with a uniform luminance and known EV100.
#include "test-scene.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
namespace gpu = engine::gpu;
namespace fs = std::filesystem;

void checkReading(const std::optional<gpu::ExposureReading>& reading, float expected) {
    if (!reading || !reading->frame || !std::isfinite(reading->metered) || !std::isfinite(reading->ev100) ||
        !std::isfinite(reading->gain) || std::abs(reading->metered - 2.f) > .02f ||
        std::abs(reading->ev100 - expected) > .02f ||
        std::abs(reading->gain - std::exp2(-expected) / 1.2f) > .005f)
        throw std::runtime_error("Expected a metered EV100 of 2 and gain for EV100 " +
                                 std::to_string(expected));
    std::printf("Metered EV100 %.3f, used %.3f, gain %.4f, frame %llu\n", reading->metered, reading->ev100,
                reading->gain, static_cast<unsigned long long>(reading->frame));
}

void check(const gpu::Config& config, const fs::path& output) {
    auto scene = gpu::test::receiverAndBlocker();
    // At 0.5 cd/m² the reflected-light meter reads log2(0.5) + 3 = 2.
    scene.nodes[0].local[0][0] = 3;
    scene.nodes[0].local[1][1] = 2;
    scene.materials[0].base = {.5f, .5f, .5f, 1};
    scene.materials[0].unlit = true;
    scene.materials[1].base = {.8f, .3f, .1f, 1};
    scene.materials[1].emissive = {2.f, .5f, .2f};
    scene.materials[1].unlit = true;
    scene.nodes[1].visible = false;
    scene.updateWorld();
    gpu::Pipeline pipeline(scene, config,
                           {.shadowResolution = 128,
                            .photometric = true,
                            .layerInspection = true,
                            .outputPass = true,
                            .bloomPyramid = true,
                            .focusBlur = true});
    std::printf("SDR output on %s\n", pipeline.adapter().c_str());
    auto view = gpu::test::camera(config);
    gpu::Effects effects{.indirect = 0, .reflections = 0, .shadows = false};
    const auto draw = [&](const char* name) {
        pipeline.draw(view, {}, effects);
        pipeline.capture(output / (std::string("output-") + name + ".png"));
    };
    if (pipeline.exposure())
        throw std::runtime_error("Exposure available before first draw");
    draw("manual");
    if (!pipeline.exposure() || pipeline.exposure()->gain != 1 || pipeline.output().hdr)
        throw std::runtime_error("Expected manual gain 1 and SDR output");
#ifdef ENGINE_EXPERIMENTAL_VULKAN
    pipeline.setOutput({.hdr = gpu::Hdr::available});
    if (pipeline.output().hdr || pipeline.output().reason.empty())
        throw std::runtime_error("Expected an explicit SDR fallback");
    try {
        pipeline.setOutput({.hdr = gpu::Hdr::always});
        throw std::runtime_error("Accepted forced Vulkan HDR");
    } catch (const std::invalid_argument&) {
    }
    pipeline.setOutput({});
#endif
    effects.exposure.mode = gpu::ExposureMode::automatic;
    effects.exposure.seconds = 1.f / 60;
    view.cut = true;
    draw("auto");
    checkReading(pipeline.exposure(), 2);
    const gpu::RenderTarget feed{144, 96};
    pipeline.setTargets({&feed, 1});
    auto target = view;
    target.width = feed.width;
    target.height = feed.height;
    auto other = effects;
    other.exposure.compensation = 1;
    pipeline.renderTo(0, target, {}, other);
    view.cut = false;
    draw("independent");
    checkReading(pipeline.exposure(), 2);
    checkReading(pipeline.exposure(0), 1);
    pipeline.setTargets({});
    pipeline.resize(253, 171);
    view.width = 253;
    view.height = 171;
    view.camera.aspect = 253.f / 171.f;
    effects.exposure.compensation = 1;
    draw("resized");
    checkReading(pipeline.exposure(), 1);
    pipeline.resize(config.width, config.height);
    view = gpu::test::camera(config);
    effects.exposure = {};
    draw("restored");

    scene.nodes[1].visible = true;
    scene.updateWorld();
    draw("edge");
    effects.finish.sharpen = 1;
    draw("sharpen");
    effects.finish.sharpen = 0;
    effects.finish.bloomFilter = gpu::BloomFilter::pyramid;
    effects.finish.bloom = 1;
    draw("bloom");
    effects.finish = {};
    effects.finish.debug = gpu::Finish::layers;
    draw("layers");
    if (pipeline.layerShown() != gpu::PictureLayer::overdraw)
        throw std::runtime_error("Expected overdraw inspection");
    effects.finish = {};
    effects.finish.focusDistance = 3;
    effects.finish.defocus = 24;
    draw("focus");
    if (pipeline.focusBlur() != gpu::FocusTechnique::layered)
        throw std::runtime_error("Expected layered focus");
    effects.finish = {};
    draw("reset");
    if (pipeline.focusBlur() != gpu::FocusTechnique::none)
        throw std::runtime_error("Failed to disable focus");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 3)
        throw std::invalid_argument("Supply the staged shader directory and an output directory");
    std::filesystem::create_directories(argv[2]);
    check({.width = 288, .height = 192, .shaderDirectory = argv[1]}, argv[2]);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Output test failed. %s\n", error.what());
    return 1;
}
