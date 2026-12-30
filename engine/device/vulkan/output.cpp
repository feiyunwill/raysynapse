// SPDX-License-Identifier: MIT
#include "output.hpp"
#include "focus.hpp"
#include "../hud.hpp"
#include "../passes/focus.hpp"
#include <utility>

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

void orderCompute(VkCommandBuffer cmd, bool finished) {
    // The meter accumulates into bins. Adaptation reads and clears the bins,
    // replacing the gain the linear resolve just sampled. The display, next
    // resolve and a nonblocking host query can then see the new gain.
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (finished)
        memory.dstAccessMask |= VK_ACCESS_HOST_READ_BIT;
    const auto computeStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const auto shaderStages = computeStage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    vkCmdPipelineBarrier(cmd, finished ? computeStage : shaderStages,
                         finished ? shaderStages | VK_PIPELINE_STAGE_HOST_BIT : computeStage, 0, 1, &memory,
                         0, nullptr, 0, nullptr);
}

// The first half reduces the linear picture. The second half adds each coarse
// level back to the corresponding finer one, ending at half the view size.
struct Bloom {
    struct Step {
        Image result;
        VkDescriptorSet set{};
        VkPipeline pipeline{};
    };
    std::vector<Step> steps;
    Buffer constants;
    Pool pool;

    Bloom(Context& ctx, VkDescriptorSetLayout schema, VkSampler edges, VkPipeline down, VkPipeline up,
          const Image& source) {
        const auto d = ctx.device;
        const auto levels = detail::bloomLevels(source.extent.width, source.extent.height);
        const auto passes = 2 * levels - 1;
        const auto stride =
            (std::max)(VkDeviceSize(32), ctx.properties.limits.minUniformBufferOffsetAlignment);
        constants = Buffer(ctx, passes * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        pool = descriptorPool(d, passes,
                              {{uniform, passes},
                               {texture, passes * 2},
                               {filter, passes},
                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, passes}});
        steps.reserve(passes);
        const auto add = [&](const Image& input, const Image& fine, VkExtent2D extent, VkPipeline pipeline) {
            const auto offset = steps.size() * stride;
            const auto w = float(input.extent.width), h = float(input.extent.height);
            const auto a = float(extent.width), b = float(extent.height);
            const float size[] = {w, h, 1.f / w, 1.f / h, a, b, 1.f / a, 1.f / b};
            constants.write(size, sizeof(size), size_t(offset));
            auto& step = steps.emplace_back();
            step.result = Image(ctx, extent, hdr, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            step.pipeline = pipeline;
            step.set = allocate(d, pool, schema);
            bindBuffer(d, step.set, 0, uniform, constants, offset, sizeof(size));
            bindTexture(d, step.set, 1, input.view);
            bindTexture(d, step.set, 2, fine.view);
            bindStorageImage(d, step.set, 3, step.result.view);
            bindSampler(d, step.set, 4, edges);
        };
        for (unsigned i = 0; i < levels; ++i) {
            const auto& input = i ? steps.back().result : source;
            add(input, input, {(input.extent.width + 1) / 2, (input.extent.height + 1) / 2}, down);
        }
        for (unsigned i = levels - 1; i > 0; --i) {
            const auto& fine = steps[i - 1].result;
            add(steps.back().result, fine, fine.extent, up);
        }
    }

    void encode(VkCommandBuffer cmd, VkPipelineLayout layout) const {
        for (const auto& step : steps) {
            const auto size = step.result.extent;
            storageTransition(cmd, step.result.image, true);
            dispatch(cmd, layout, step.pipeline, step.set, (size.width + 7) / 8, (size.height + 7) / 8);
            storageTransition(cmd, step.result.image, false);
        }
    }
};
} // namespace

HdrOutput::HdrOutput(Context& ctx, VkExtent2D size) {
    const auto device = ctx.device;
    constexpr auto layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    color = Image(ctx, size, hdr, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    pass = colorPass(device, VK_FORMAT_UNDEFINED, layout, hdr);
    overlay = overlayPass(device, hdr, layout);
    frame = framebuffer(device, pass, size, std::array{color.view});
    over = framebuffer(device, overlay, size, std::array{color.view});
}

struct OutputPass::State {
    static constexpr unsigned slots = 1u + unsigned(maxTargets);
    Context& context;
    detail::OutputTrack track{slots};
    detail::OutputTrack::View next;
    std::array<uint64_t, slots> pendingSerial{};
    bool cut = false, automatic = false, pyramid = false, blurred = false;
    float pre = 1, historyScale = 1;
    Pass window, target, linear;
    SetLayout viewBindings, computeBindings, showBindings, bloomBindings;
    Layout linearLayout, computeLayout, showLayout, bloomLayout;
    Program meter, adapt, resolve, show, extended, down, up;
    const char* displayShader;
    Sampler edges;
    std::unique_ptr<Focus> focus;

    Program program(const std::filesystem::path& directory, VkRenderPass pass) const {
        const auto d = context.device;
        return graphics(context, {.pass = pass,
                            .layout = showLayout,
                            .vs = shader(d, directory / "output-vs.spv"),
                            .ps = shader(d, directory / displayShader),
                            .mesh = false,
                            .twoSided = true,
                            .depth = false});
    }

    struct Camera {
        Image scene;
        std::array<Framebuffer, 2> histories;
        Framebuffer output, foreground;
        Buffer uniforms, bins, gain;
        std::unique_ptr<Bloom> glow;
        std::unique_ptr<Focus::Camera> blur;
        Pool pool;
        VkDescriptorSet previous{}, histogram{}, display{};

        Camera(State& state, unsigned slot, const Image& color, const std::array<Image, 2>& history) {
            auto& ctx = state.context;
            const auto d = ctx.device;
            const auto extent = color.extent;
            scene = Image(ctx, extent, hdr, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            for (unsigned i = 0; i < 2; ++i)
                histories[i] = framebuffer(d, state.linear, extent, std::array{scene.view, history[i].view});
            output = framebuffer(d, slot ? state.target : state.window, extent, std::array{color.view});
            uniforms = Buffer(ctx, sizeof(detail::OutputFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            constexpr std::array<uint32_t, detail::outputBins * 2> blank{};
            bins = Buffer(ctx, sizeof(blank), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            bins.write(blank.data(), sizeof(blank));
            // Each view owns a separate two-float4 state. No dynamic offset or
            // shared range can alias a different camera's reading.
            gain = Buffer(ctx, sizeof(float) * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            gain.write(blank.data(), size_t(gain.size));
            pool = descriptorPool(d, 3, {{uniform, 2}, {texture, 3}, {storage, 4}, {filter, 1}});
            previous = allocate(d, pool, state.viewBindings);
            bindBuffer(d, previous, 0, storage, gain);
            histogram = allocate(d, pool, state.computeBindings);
            bindBuffer(d, histogram, 0, uniform, uniforms);
            bindTexture(d, histogram, 1, scene.view);
            bindBuffer(d, histogram, 2, storage, bins);
            bindBuffer(d, histogram, 3, storage, gain);
            display = allocate(d, pool, state.showBindings);
            bindBuffer(d, display, 0, uniform, uniforms);
            bindTexture(d, display, 1, scene.view);
            bindBuffer(d, display, 4, storage, gain);
            bindTexture(d, display, 5, scene.view);
            bindSampler(d, display, 6, state.edges);
        }
    };
    std::array<std::unique_ptr<Camera>, slots> views;

    State(Context& ctx, const Config& config, const Quality& quality, VkDescriptorSetLayout inputs,
          bool temporal)
        : context(ctx) {
        const auto d = ctx.device;
        const auto load = [&](std::string name) {
            return shader(d, config.shaderDirectory / (name + ".spv"));
        };
        edges = sampler(d, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT);
        window = colorPass(d, VK_FORMAT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output, false,
                           VK_SAMPLE_COUNT_1_BIT, false, false, false, false, {.reused = true});
        target = colorPass(d, VK_FORMAT_UNDEFINED, sampled, output, false, VK_SAMPLE_COUNT_1_BIT, false,
                           false, false, false, {.reused = true});
        linear = colorPass(d, VK_FORMAT_UNDEFINED, sampled, hdr, true, VK_SAMPLE_COUNT_1_BIT, false, false,
                           false, false, {.reused = quality.lobes && quality.screenReflections});
        viewBindings = descriptorLayout(d, {{0, storage, fragment}});
        computeBindings = descriptorLayout(
            d, {{0, uniform, compute}, {1, texture, compute}, {2, storage, compute}, {3, storage, compute}});
        showBindings = descriptorLayout(d, {{0, uniform, fragment},
                                            {1, texture, fragment},
                                            {4, storage, fragment},
                                            {5, texture, fragment},
                                            {6, filter, fragment}});
        linearLayout = pipelineLayout(d, {inputs, viewBindings});
        computeLayout = pipelineLayout(d, {computeBindings});
        showLayout = pipelineLayout(d, {showBindings});
        // The meter uses a 16x16 group. Vulkan 1.1 guarantees only 128
        // invocations. Keep the manual display effects available there.
        if (ctx.properties.limits.maxComputeWorkGroupInvocations >= 256) {
            meter = computePipeline(ctx, computeLayout, load("output-meter"));
            adapt = computePipeline(ctx, computeLayout, load("output-adapt"));
        }
        const std::string prefix = std::string(quality.openSky && temporal ? "open-sky-"
                                               : quality.atmosphere        ? "atmosphere-"
                                                                           : "physical-") +
                                   (temporal ? "temporal-linear-" : "linear-");
        resolve =
            graphics(ctx, {.pass = linear,
                         .layout = linearLayout,
                         .vs = load("resolve-vs"),
                         .ps = load(prefix + (quality.sceneSamples == 4 ? "resolve4-ps" : "resolve-ps")),
                         .mesh = false,
                         .twoSided = true,
                         .depth = false,
                         .dual = true});
        displayShader = quality.openSky ? "open-sky-output-ps.spv" : "output-ps.spv";
        show = program(config.shaderDirectory, window);
        if (quality.bloomPyramid) {
            bloomBindings = descriptorLayout(d, {{0, uniform, compute},
                                                 {1, texture, compute},
                                                 {2, texture, compute},
                                                 {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, compute},
                                                 {4, filter, compute}});
            bloomLayout = pipelineLayout(d, {bloomBindings});
            down = computePipeline(ctx, bloomLayout, load("bloom-down"));
            up = computePipeline(ctx, bloomLayout, load("bloom-up"));
        }
        if (quality.focusBlur)
            focus = std::make_unique<Focus>(ctx, config.shaderDirectory);
    }

    void poll() {
        for (unsigned i = 0; i < slots; ++i) {
            if (!pendingSerial[i] || !context.finished(pendingSerial[i]))
                continue;
            if (views[i]) {
                std::array<float, 8> values{};
                views[i]->gain.read(values.data(), sizeof(values));
                track.read(i, track.generation(i), detail::parseReading(values.data()));
            }
            pendingSerial[i] = 0;
        }
    }
};

OutputPass::OutputPass(Context& ctx, const Config& config, const Quality& quality,
                       VkDescriptorSetLayout inputs, bool temporal)
    : state(std::make_unique<State>(ctx, config, quality, inputs, temporal)) {}

OutputPass::~OutputPass() = default;

float OutputPass::begin(unsigned slot, float hostGain, bool cut, const Effects& effects) {
    auto& p = *state;
    p.poll();
    p.automatic = effects.exposure.mode == ExposureMode::automatic;
    if (p.automatic && !p.meter)
        throw std::invalid_argument(
            "Automatic exposure needs at least 256 Vulkan compute invocations per group");
    p.cut = cut;
    // Only successful submissions count. A failed prepare or recording must
    // leave the last frame, cut and pre-exposure unchanged.
    auto& current = p.track.views.at(slot);
    p.next = current;
    p.pre = p.track.begin(slot, hostGain, cut, p.automatic);
    p.historyScale = p.track.historyScale(slot, p.pre);
    std::swap(p.next, current);
    return p.pre;
}

std::optional<ExposureReading> OutputPass::reading(unsigned slot) {
    state->poll();
    return state->track.latest(slot);
}

void OutputPass::retainWindow(OutputPass& previous) {
    // The raster switch waited for the previous submission. Publish a
    // pending read before retiring its gain buffer. The next frame is a
    // cut, so only the CPU meter record follows the window.
    previous.state->poll();
    state->track.views[0] = previous.state->track.views[0];
}

void OutputPass::forget(unsigned slot) {
    auto& p = *state;
    p.pendingSerial.at(slot) = 0;
    p.track.forget(slot);
    p.views.at(slot).reset();
}

VkRenderPass OutputPass::hudPass() const {
    return state->window;
}

void OutputPass::enableHdr(const std::filesystem::path& directory, VkRenderPass pass) {
    if (!state->extended)
        state->extended = state->program(directory, pass);
}

bool OutputPass::prepare(unsigned slot, const Effects& effects, detail::Constants& frame, const Image& color,
                         const std::array<Image, 2>& history, bool drops, const HdrOutput* high,
                         unsigned write, VkImageView feedback) {
    auto& p = *state;
    p.pyramid = detail::pyramidBloom(effects.finish);
    p.blurred = passes::focus::select(detail::defocuses(effects), bool(p.focus)) == FocusTechnique::layered;
    if (!high && !drops && !p.automatic && !p.pyramid && !p.blurred && !detail::sharpens(effects.finish))
        return false;
    auto& camera = p.views.at(slot);
    if (!camera)
        camera = std::make_unique<State::Camera>(p, slot, color, history);
    if (p.blurred) {
        if (!camera->blur)
            camera->blur = std::make_unique<Focus::Camera>(p.context, *p.focus, camera->scene, history, slot);
        const auto& lens = effects.finish;
        camera->blur->prepare(detail::focusFrame(color.extent.width, color.extent.height, lens.focusDistance,
                                                 lens.defocus, lens.maxBlurPixels),
                              p.context.device, write, feedback);
        frame.optics.y = 0; // Keep shutter streaks in resolve, defer defocus to the layers.
    }
    if (p.pyramid && !camera->glow) {
        if (!p.down)
            throw std::invalid_argument("Bloom pyramid requires Quality::bloomPyramid");
        camera->glow =
            std::make_unique<Bloom>(p.context, p.bloomBindings, p.edges, p.down, p.up, camera->scene);
        bindTexture(p.context.device, camera->display, 5, camera->glow->steps.back().result.view);
    }
    frame.temporal.w = p.automatic && !p.cut ? p.historyScale : -p.historyScale;
    const auto finish = detail::outputFrame(
        effects.exposure,
        {frame.finishTone, detail::finishEnabled(effects.finish),
         p.pyramid ? .25f * effects.finish.bloom : 0.f, effects.finish.sharpen},
        p.pre, p.cut, 0, color.extent.width, color.extent.height, high != nullptr,
        high ? high->headroom : 1.f, high ? high->white : 1.f, p.next.frames);
    camera->uniforms.write(&finish, sizeof(finish));
    return true;
}

VkFramebuffer OutputPass::foreground(unsigned slot, VkRenderPass pass) {
    auto& camera = *state->views.at(slot);
    if (!camera.foreground)
        camera.foreground =
            framebuffer(state->context.device, pass, camera.scene.extent, std::array{camera.scene.view});
    return camera.foreground;
}

VkRenderPass OutputPass::linearPass() const {
    return state->linear;
}
VkDescriptorSet OutputPass::beginLinear(VkCommandBuffer cmd, unsigned slot, unsigned write) {
    auto& p = *state;
    const auto& camera = *p.views.at(slot);
    beginPass(cmd, p.linear, camera.histories[write], camera.scene.extent, {}, true, -1.f);
    return camera.previous;
}
void OutputPass::resolve(VkCommandBuffer cmd, unsigned slot, unsigned write, VkDescriptorSet source) {
    auto& p = *state;
    const std::array sets{source, beginLinear(cmd, slot, write)};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.resolve);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.linearLayout, 0, 2, sets.data(), 0,
                            nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
}

void OutputPass::finish(VkCommandBuffer cmd, unsigned slot, unsigned write, const HdrOutput* high) {
    auto& p = *state;
    const auto& camera = *p.views.at(slot);
    const auto extent = camera.scene.extent;
    if (p.blurred)
        camera.blur->encode(cmd, write);
    if (p.automatic) {
        dispatch(cmd, p.computeLayout, p.meter, camera.histogram, (extent.width + 31) / 32,
                 (extent.height + 31) / 32);
        orderCompute(cmd, false);
        dispatch(cmd, p.computeLayout, p.adapt, camera.histogram, 1, 1);
        orderCompute(cmd, true);
    }
    if (p.pyramid)
        camera.glow->encode(cmd, p.bloomLayout);
    beginPass(cmd,
              high   ? high->pass
              : slot ? p.target
                     : p.window,
              high ? high->frame : camera.output, extent, {}, false, -1.f);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, high ? p.extended : p.show);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.showLayout, 0, 1, &camera.display, 0,
                            nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void OutputPass::submitted(unsigned slot, uint64_t serial) {
    state->track.views[slot] = state->next;
    if (state->automatic)
        state->pendingSerial.at(slot) = serial;
}
} // namespace engine::gpu::vk
