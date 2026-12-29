// SPDX-License-Identifier: MIT
// Compare automatic exposure with a uniform luminance and known EV100.
#include "hdr-tests.hpp"
#include "test-scene.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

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

#ifdef ENGINE_EXPERIMENTAL_VULKAN
// Draw over a black HUD rectangle with a host command. The first draw
// exercises ordinary SDR resolve and the second uses the FP16 output pass.
void checkLastPass(gpu::Pipeline& pipeline, const gpu::Config& config, const fs::path& output) {
    struct Panel final : gpu::LastPass {
        unsigned calls = 0;
        void draw(const Frame& f) override {
            const bool high = calls != 0;
            if (!f.instance || !f.physical || !f.device || !f.queue || !f.commands || !f.pass ||
                f.width < 16 || f.height < 16 || high != f.hdr || f.white != (high ? 2.f : 1.f) ||
                f.format != uint32_t(high ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM))
                throw std::runtime_error("Invalid Vulkan LastPass frame");
            VkClearAttachment color{};
            color.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            color.clearValue.color.float32[1] = f.white;
            color.clearValue.color.float32[3] = 1.f;
            const VkClearRect area{{{0, 0}, {16, 16}}, 0, 1};
            vkCmdClearAttachments(f.commands, 1, &color, 1, &area);
            ++calls;
        }
    } panel;
    auto view = gpu::test::camera(config);
    gpu::Effects effects{};
    effects.lastPass = &panel;
    gpu::Hud hud;
    hud.rect({0, 0, 32, 32}, {0, 0, 0, 1});
    pipeline.setHud(hud);
    const gpu::RenderTarget feed{144, 96};
    pipeline.setTargets({&feed, 1});
    auto target = view;
    target.width = feed.width;
    target.height = feed.height;
    pipeline.renderTo(0, target, {}, effects);
    if (panel.calls)
        throw std::runtime_error("A render target invoked LastPass");
    pipeline.draw(view, {}, effects);
    pipeline.setTargets({});
    pipeline.setOutput({.hdr = gpu::Hdr::always, .paperWhite = 160});
    pipeline.draw(view, {}, effects);
    const auto path = output / "last-pass-frame.pfm";
    pipeline.capture(path);
    std::ifstream in(path, std::ios::binary);
    std::string magic;
    uint32_t width{}, height{};
    float scale{};
    if (!(in >> magic >> width >> height >> scale) || magic != "PF" || width != config.width ||
        height != config.height || in.get() != '\n')
        throw std::runtime_error("Expected a raw LastPass capture");
    // PFM stores the bottom scan line first. Read the top left pixel.
    in.seekg(std::streamoff(width) * (height - 1) * 3 * sizeof(float), std::ios::cur);
    float pixel[3]{};
    if (!in.read(reinterpret_cast<char*>(pixel), sizeof(pixel)) || panel.calls != 2 || pixel[0] != 0 ||
        pixel[1] != 2 || pixel[2] != 0)
        throw std::runtime_error("LastPass did not draw over the HUD at paper white");
    pipeline.setHud({});
    pipeline.setOutput({});
}
#endif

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
    gpu::test::checkHdr(pipeline, config, output);
#ifdef ENGINE_EXPERIMENTAL_VULKAN
    checkLastPass(pipeline, config, output);
#endif
}

struct TempCapture {
    fs::path path;
    ~TempCapture() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

std::vector<std::uint8_t> captureBytes(const gpu::Pipeline& pipeline, const fs::path& path) {
    pipeline.capture(path);
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("Cannot open temporary output capture " + path.string());
    std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>(in), {});
    if (bytes.empty())
        throw std::runtime_error("Temporary output capture is empty");
    return bytes;
}

// Consecutive offscreen + main automatic exposure frames with no intermediate
// waits, verifying both views' readbacks stay independent and non-clobbered
// across reset and compensation swaps, and pixels match the serialized path.
void checkOverlapExposure(const gpu::Config& config, const fs::path& output) {
    const TempCapture temp{output / ".overlap-output-tmp.png"};
    const auto run = [&](bool serialize) {
        auto scene = gpu::test::receiverAndBlocker();
        scene.nodes[0].local[0][0] = 3;
        scene.nodes[0].local[1][1] = 2;
        scene.materials[0].base = {.5f, .5f, .5f, 1};
        scene.materials[0].unlit = true;
        scene.nodes[1].visible = false;
        scene.updateWorld();
        gpu::Pipeline pipeline(scene, config,
                               {.shadowResolution = 128, .photometric = true, .outputPass = true});
        const gpu::RenderTarget feed{144, 96};
        pipeline.setTargets({&feed, 1});
        gpu::Hud hud;
        hud.target(0, {8, 8, feed.width, feed.height});
        hud.rect({8, 120, 64, 24}, {.2f, .4f, .6f, 1});
        pipeline.setHud(hud);

        auto view = gpu::test::camera(config);
        auto target = view;
        target.width = feed.width;
        target.height = feed.height;
        gpu::Effects mainEffects{.indirect = 0, .reflections = 0, .shadows = false};
        mainEffects.exposure.mode = gpu::ExposureMode::automatic;
        mainEffects.exposure.seconds = 1.f / 60;
        auto targetEffects = mainEffects;
        targetEffects.exposure.compensation = 1;

        const auto step = [&](unsigned tick, bool cut, bool waitEach) {
            view.cut = target.cut = cut;
            view.camera.eye.x = .01f * float(tick);
            target.camera.eye.x = -.01f * float(tick);
            view.time = target.time = float(tick) / 60.f;
            pipeline.renderTo(0, target, {}, targetEffects);
            if (waitEach)
                pipeline.capture(temp.path);
            pipeline.draw(view, {}, mainEffects);
            if (waitEach)
                pipeline.capture(temp.path);
        };

        // Warmup establishes initial exposure readings for both views and valid capture state.
        step(0, true, false);
        const auto startPng = captureBytes(pipeline, temp.path);
        const auto mainStart = pipeline.exposure();
        const auto targetStart = pipeline.exposure(0);
        checkReading(mainStart, 2);
        checkReading(targetStart, 1);

        // Wait-free consecutive burst before reset: mid-flight polls must never swap/clobber views.
        for (unsigned i = 1; i <= 3; ++i) {
            step(i, false, serialize);
            if (const auto r = pipeline.exposure())
                checkReading(r, 2);
            if (const auto r = pipeline.exposure(0))
                checkReading(r, 1);
        }

        // Reset mid-burst and swap compensations so stale/clobbered readbacks stand out immediately.
        pipeline.reset();
        mainEffects.exposure.compensation = 1;
        targetEffects.exposure.compensation = -1;
        for (unsigned i = 4; i <= 7; ++i)
            step(i, false, serialize);

        const auto finalPng = captureBytes(pipeline, temp.path);
        const auto mainEnd = pipeline.exposure();
        const auto targetEnd = pipeline.exposure(0);
        checkReading(mainEnd, 1);
        checkReading(targetEnd, 3);
        if (mainEnd->frame != 8 || targetEnd->frame != 8 || mainEnd->frame <= mainStart->frame ||
            targetEnd->frame <= targetStart->frame)
            throw std::runtime_error("Overlapped automatic exposure readback dropped or stalled a view");
        return std::pair{startPng, finalPng};
    };

    const auto [overlappedStart, overlappedFinal] = run(false);
    const auto [serializedStart, serializedFinal] = run(true);
    if (overlappedStart != serializedStart)
        throw std::runtime_error("Overlap exposure warmup diverged from serialized baseline");
    if (overlappedFinal == overlappedStart)
        throw std::runtime_error("Overlapped exposure output did not reflect post-reset compensation swap");
    if (overlappedFinal != serializedFinal)
        throw std::runtime_error("Overlapped offscreen+main exposure output diverged from serialized path");
    std::puts("Overlapped offscreen+main exposure matched serialized readings and output");
}
} // namespace

int main(int argc, char** argv) try {
    auto config = engine::gpu::test::captureConfig(argc, argv);
    config.width = 288;
    config.height = 192;
    check(config, argv[2]);
    checkOverlapExposure(config, argv[2]);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Output test failed. %s\n", error.what());
    return 1;
}
