// SPDX-License-Identifier: MIT
#include "transport-passes.hpp"
#include "hud.hpp"
#include "occlusion.hpp"
#include "output.hpp"
#include "pages.hpp"
#include "../fog.hpp"
#include "../../materials/sky.hpp"
#include "../../render/atmosphere.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace engine::gpu::vk {
namespace {
constexpr VkImageUsageFlags sampledTarget = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;

struct LightSurfaces {
    Image a, b, depth;
    Framebuffer frame;
    LightSurfaces(Context& context, VkExtent2D extent, VkRenderPass pass, VkFormat depthType,
                  VkSampleCountFlagBits samples, bool sampleDepth = false)
        : a(context, extent, hdr, sampledTarget, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, samples),
          b(context, extent, hdr, sampledTarget, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, samples),
          depth(context, extent, depthType,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (sampleDepth ? VK_IMAGE_USAGE_SAMPLED_BIT : 0),
                VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1, samples),
          frame(framebuffer(context.device, pass, extent, std::array{a.view, b.view, depth.view})) {}
};

// Before a first resolve, the previous history still needs a defined sampled
// layout. A monitor material can also be visible before its first renderTo().
void clearSampled(VkCommandBuffer cmd, const Image& image, float alpha) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = image.image;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
    const VkClearColorValue black{{0, 0, 0, alpha}};
    vkCmdClearColorImage(cmd, image.image, barrier.newLayout, &black, 1, &barrier.subresourceRange);
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = sampled;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
}

unsigned maxExtent(const Context& context) {
    const auto& limits = context.properties.limits;
    return (std::min)({limits.maxImageDimension2D, limits.maxFramebufferWidth, limits.maxFramebufferHeight,
                       limits.maxViewportDimensions[0], limits.maxViewportDimensions[1]});
}
} // namespace

struct TransportPasses::State {
    Context& context;
    Pages* pages;
    std::filesystem::path directory;
    VkFormat depthType;
    VkSampleCountFlagBits samples;
    bool lit, reversed, split;
    Buffer constants, numbers, local, air;
    Image environment, atmosphere, emptyReflection, panorama;
    Sampler wrap, clamp;
    Pass sunPass, scenePass, afterDepth, outputPass, feedPass;
    std::unique_ptr<Contacts> contacts;
    SetLayout sunBindings, sceneBindings, resolveBindings, skyBindings;
    Layout sunLayout, sceneLayout, resolveLayout, skyLayout;
    std::unique_ptr<LightSurfaces> sun;
    Pool pool;
    VkDescriptorSet lightSet{}, sceneSet{}, skySet{};
    using Sides = std::array<Program, 2>;
    Sides light, solids, blends;
    std::optional<Sides> cutouts, integrated, alternate, invalidated, layers, maskedLayers;
    std::optional<Sides> depth, holes;
    Program resolve, sky;
    std::unique_ptr<Occlusion> occlusion;

    struct Camera {
        RenderTarget shape;
        LightSurfaces scene;
        Occlusion::Camera field;
        Framebuffer prepass;
        Image color;
        View monitor;
        std::array<Image, 2> history;
        std::array<Framebuffer, 2> frames;
        Pool pool;
        std::array<VkDescriptorSet, 2> sets{};
        unsigned write = 0;
        bool valid = false;

        Camera(State& state, RenderTarget desc, bool display)
            : shape(desc), scene(state.context, {desc.width, desc.height}, state.scenePass, state.depthType,
                                 state.samples, state.occlusion || state.contacts) {
            auto& ctx = state.context;
            const auto device = ctx.device;
            const auto extent = scene.a.extent;
            if (state.contacts)
                prepass =
                    framebuffer(device, state.contacts->depthPass, extent, std::array{scene.depth.view});
            const bool show = desc.material != UINT32_MAX;
            color = Image(ctx, extent, output,
                          display ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                                  : sampledTarget | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                          show ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0);
            if (show) {
                VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                info.image = color.image;
                info.viewType = VK_IMAGE_VIEW_TYPE_2D;
                info.format = VK_FORMAT_R8G8B8A8_SRGB;
                info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                monitor = View::make(device, "create monitor view", vkCreateImageView, &info);
            }
            pool = descriptorPool(device, 2, {{uniform, 2}, {texture, 8}, {filter, 2}});
            for (auto& h : history)
                h = Image(ctx, extent, hdr, sampledTarget | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            for (unsigned i = 0; i < 2; ++i) {
                frames[i] = framebuffer(device, display ? state.outputPass : state.feedPass, extent,
                                        std::array{color.view, history[i].view});
                const auto set = sets[i] = allocate(device, pool, state.resolveBindings);
                bindBuffer(device, set, 0, uniform, state.constants);
                bindTexture(device, set, 1, scene.a.view);
                bindTexture(device, set, 2, scene.b.view);
                bindTexture(device, set, 3, history[1 - i].view);
                bindSampler(device, set, 4, state.clamp);
                if (state.atmosphere.view)
                    bindTexture(device, set, 5, state.atmosphere.view);
            }
        }
    };
    std::unique_ptr<Camera> window;
    struct Feeds {
        std::vector<std::unique_ptr<Camera>> cameras;
        std::vector<VkImageView> sources;
        std::vector<uint8_t> drawn;
        Geometry::Bindings monitors;
    } feeds;
    std::unique_ptr<OutputPass> mapping;
    std::unique_ptr<HudPass> hud, mappedHud;

    State(Context& ctx, const Config& config, const Quality& quality, const Geometry& geometry,
          Pages* shadows)
        : context(ctx), pages(shadows), directory(config.shaderDirectory), depthType(depthFormat(ctx)),
          samples(quality.sceneSamples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT),
          lit(quality.photometric), reversed(quality.reversedDepth), split(!ctx.features.independentBlend),
          constants(ctx, sizeof(detail::Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
          wrap(sampler(ctx.device, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                       quality.photometric && ctx.features.samplerAnisotropy
                           ? (std::min)(8.f, ctx.properties.limits.maxSamplerAnisotropy)
                           : 1.f)),
          clamp(sampler(ctx.device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)) {
        if (quality.shadowResolution > maxExtent(ctx))
            throw std::invalid_argument("Sun map exceeds Vulkan framebuffer limits");
        if (quality.sampleCutouts && !ctx.features.sampleRateShading)
            throw std::invalid_argument("Quality::sampleCutouts requires Vulkan sampleRateShading");
        if (bool(quality.shadowPages) != bool(pages))
            throw std::logic_error("Missing or unexpected Vulkan shadow pages");
        const auto d = ctx.device;
        sunPass = colorPass(d, depthType, sampled, hdr, true);
        scenePass = colorPass(d, depthType, sampled, hdr, true, samples, split, split && lit,
                              quality.ambientOcclusion);
        if (quality.contactShadows) {
            contacts = std::make_unique<Contacts>(ctx, config, depthType, samples);
            afterDepth = colorPass(d, depthType, sampled, hdr, true, samples, split, split && lit,
                                   quality.ambientOcclusion, true);
        }
        outputPass = colorPass(d, VK_FORMAT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, output, true,
                               VK_SAMPLE_COUNT_1_BIT, split);
        feedPass = colorPass(d, VK_FORMAT_UNDEFINED, sampled, output, true, VK_SAMPLE_COUNT_1_BIT, split);
        const VkExtent2D size{quality.shadowResolution, quality.shadowResolution};
        sun = std::make_unique<LightSurfaces>(ctx, size, sunPass, depthType, VK_SAMPLE_COUNT_1_BIT);
        std::vector<uint32_t> ids((std::max)(geometry.draws.size(), size_t(1)));
        std::iota(ids.begin(), ids.end(), 0u);
        numbers = Buffer(ctx, ids.size() * sizeof(uint32_t), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        numbers.write(ids.data(), size_t(numbers.size));

        std::vector<Slot> sunSlots{{0, uniform}, {1, storage}, {2, filter, fragment}};
        auto sceneSlots = sunSlots;
        sceneSlots.reserve(16);
        sceneSlots.insert(sceneSlots.end(), {{3, texture, fragment}, {4, texture, fragment}});
        std::vector<Slot> resolveSlots{{0, uniform, fragment},
                                       {1, texture, fragment},
                                       {2, texture, fragment},
                                       {3, texture, fragment},
                                       {4, filter, fragment}};
        if (lit) {
            std::vector<uint16_t> stacked;
            const auto atlas = detail::environmentUpload(quality, stacked);
            environment =
                uploadedImage(ctx, {atlas.width, atlas.height}, 1, hdr, std::as_bytes(atlas.pixels));
            sceneSlots.insert(sceneSlots.end(), {{5, storage, fragment}, {6, texture, fragment}});
            if (quality.ambientOcclusion) {
                if (pages && !quality.atmosphere &&
                    ctx.properties.limits.maxPerStageDescriptorStorageBuffers < 5)
                    throw std::invalid_argument(
                        "Vulkan page shadows with ambient occlusion need five fragment storage buffers");
                occlusion = std::make_unique<Occlusion>(ctx, config, quality.sceneSamples);
                sceneSlots.push_back({13, storage, fragment});
            }
            if (pages)
                sceneSlots.insert(sceneSlots.end(), {{7, storage, fragment},
                                                     {8, texture, fragment},
                                                     {9, filter, fragment},
                                                     {10, filter, fragment}});
            if (const auto* data = quality.atmosphere) {
                atmosphere = uploadedImage(ctx, {data->width, data->height}, 1, hdr,
                                           std::as_bytes(std::span(data->rgba16f)));
                sunSlots.push_back({11, texture, fragment});
                sceneSlots.push_back({11, texture, fragment});
                resolveSlots.push_back({5, texture, fragment});
            } else {
                constexpr std::array<uint32_t, detail::fogHeaderWords> empty{};
                air = Buffer(ctx, sizeof(empty), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                air.write(empty.data(), sizeof(empty));
                constexpr std::array<std::byte, 8> black{};
                emptyReflection = uploadedImage(ctx, {1, 1}, 1, hdr, black);
                sceneSlots.insert(
                    sceneSlots.end(),
                    {{12, storage, fragment}, {14, texture, fragment}, {19, texture, fragment}});
            }
        }
        sunBindings = descriptorLayout(d, sunSlots);
        sceneBindings = descriptorLayout(d, sceneSlots);
        resolveBindings = descriptorLayout(d, resolveSlots);
        sunLayout = pipelineLayout(d, {sunBindings, geometry.materials});
        sceneLayout = pipelineLayout(d, {sceneBindings, geometry.materials});
        resolveLayout = pipelineLayout(d, {resolveBindings});
        pool = descriptorPool(d, 3, {{uniform, 2}, {texture, 7}, {filter, 4}, {storage, 6}});
        lightSet = allocate(d, pool, sunBindings);
        sceneSet = allocate(d, pool, sceneBindings);
        for (auto set : {lightSet, sceneSet}) {
            bindBuffer(d, set, 0, uniform, constants);
            bindBuffer(d, set, 1, storage, geometry.instances);
            bindSampler(d, set, 2, wrap);
        }
        bindTexture(d, sceneSet, 3, sun->a.view);
        bindTexture(d, sceneSet, 4, sun->b.view);
        if (lit)
            bindTexture(d, sceneSet, 6, environment.view);
        if (pages)
            pages->bind(sceneSet);
        if (atmosphere.view) {
            bindTexture(d, lightSet, 11, atmosphere.view);
            bindTexture(d, sceneSet, 11, atmosphere.view);
        } else if (lit) {
            bindBuffer(d, sceneSet, 12, storage, air);
            bindTexture(d, sceneSet, 14, emptyReflection.view);
            bindTexture(d, sceneSet, 19, emptyReflection.view);
        }
        if (const auto* data = quality.sky) {
            panorama =
                uploadedImage(ctx, {data->width, data->height}, data->levels,
                              VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, std::as_bytes(std::span(data->rgb9e5)));
            skyBindings = descriptorLayout(d, {{0, texture, fragment}});
            skyLayout = pipelineLayout(d, {sceneBindings, skyBindings});
            skySet = allocate(d, pool, skyBindings);
            bindTexture(d, skySet, 0, panorama.view);
        }
        programs(quality);
        if (quality.outputPass)
            mapping = std::make_unique<OutputPass>(ctx, config, quality, resolveBindings);
    }

    void programs(const Quality& quality) {
        const auto d = context.device;
        const auto load = [&](std::string name) { return shader(d, directory / (name + ".spv")); };
        const std::string prefix = atmosphere.view ? "atmosphere-" : lit ? "physical-" : "";
        const auto camera = std::string(occlusion ? "occlusion-" : "") +
                            (pages ? detail::pageProgram(quality) : "scene") + "-ps";
        const auto sunVS = load("light-vs"), sunPS = load(prefix + "light-ps");
        const auto cameraVS = load(quality.differentialMotion      ? "physical-motion-scene-vs"
                                   : quality.directionalRefinement ? "pages-scene-vs"
                                                                   : "scene-vs");
        const auto cameraPS = load(quality.differentialMotion ? "physical-motion-scene-ps" : prefix + camera);
        const auto pair = [d](Graphics g) {
            Sides sides;
            sides[0] = graphics(d, g);
            g.twoSided = true;
            sides[1] = graphics(d, g);
            return sides;
        };
        light = pair({.pass = sunPass,
                      .layout = sunLayout,
                      .vs = sunVS,
                      .ps = sunPS,
                      .dual = true,
                      .compare = VK_COMPARE_OP_LESS_OR_EQUAL});
        Graphics program{.pass = scenePass,
                         .layout = sceneLayout,
                         .vs = cameraVS,
                         .ps = cameraPS,
                         .numbered = true,
                         .dual = true,
                         .samples = samples,
                         .compare = reversed ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_LESS_OR_EQUAL};
        solids = pair(program);
        if (contacts) {
            auto first = program;
            first.pass = contacts->depthPass;
            first.ps = VK_NULL_HANDLE;
            first.dual = false;
            first.depthOnly = true;
            depth = pair(first);
            if (!quality.sampleCutouts) {
                const auto cut = load("cut-depth-ps");
                first.ps = cut;
                holes = pair(first);
            }
        }
        const auto inspect = [&](Graphics count) {
            count.depthWrite = false;
            count.compare = VK_COMPARE_OP_ALWAYS;
            count.countLayers = true;
            return pair(count);
        };
        if (quality.layerInspection)
            layers = inspect(program);
        if (quality.jointFiltering) {
            const auto ps = load("physical-joint-ps");
            auto joint = program;
            joint.ps = ps;
            integrated = pair(joint);
        }
        if (quality.sampleCutouts) {
            const auto ps = load(prefix + "coverage-" + camera);
            auto coverage = program;
            coverage.ps = ps;
            coverage.perSample = true;
            cutouts = pair(coverage);
            if (quality.layerInspection)
                maskedLayers = inspect(coverage);
        }
        program.blended = true;
        program.emitter = lit;
        program.dual = !split;
        program.subpass = split ? 1 : 0;
        if (quality.separateCoverage) {
            program.invalidateMotion = !split;
            program.mask = 0xau;
            alternate = pair(program);
            program.mask = 0x5u;
        }
        blends = pair(program);
        if (lit && (split || !alternate)) {
            program.subpass = split ? 2 : 0;
            program.invalidateMotion = true;
            program.mask = ~0u;
            invalidated = pair(program);
        }
        if (panorama.view) {
            const auto vs = load("sky-vs"), ps = load("sky-ps");
            sky = graphics(d, {.pass = scenePass,
                               .layout = skyLayout,
                               .vs = vs,
                               .ps = ps,
                               .mesh = false,
                               .twoSided = true,
                               .depthWrite = false,
                               .dual = true,
                               .samples = samples,
                               .compare = VK_COMPARE_OP_EQUAL});
        }
        const auto vs = load("resolve-vs");
        const auto ps = load(prefix + (samples == VK_SAMPLE_COUNT_4_BIT ? "resolve4-ps" : "resolve-ps"));
        resolve = graphics(d, {.pass = outputPass,
                               .layout = resolveLayout,
                               .vs = vs,
                               .ps = ps,
                               .mesh = false,
                               .twoSided = true,
                               .depth = false,
                               .dual = true});
    }

    void writeLights(std::span<const uint32_t> words, VkDeviceSize required) {
        if (!lit)
            return;
        constexpr std::array<uint32_t, 4> none{};
        if (words.empty())
            words = none;
        const auto maxBytes = context.properties.limits.maxStorageBufferRange;
        required = (std::max)(VkDeviceSize(words.size_bytes()), required);
        detail::requireBuffer(required, maxBytes, "Vulkan light lists");
        if (required > local.size) {
            const auto bytes = (std::min)(std::bit_ceil(required), VkDeviceSize(maxBytes));
            local = Buffer(context, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            bindBuffer(context.device, sceneSet, 5, storage, local);
        }
        local.write(words.data(), words.size_bytes());
    }

    HudPass* prepareHud(const Hud& overlay, const Geometry& geometry, bool linear = false) {
        auto& pass = linear ? mappedHud : hud;
        if (!pass)
            pass = std::make_unique<HudPass>(context, directory, geometry.textures,
                                             linear ? mapping->hudPass() : VkRenderPass(outputPass),
                                             !linear && !split, !linear && split ? 1 : 0);
        pass->prepare(overlay, window->color.extent, feeds.sources, feeds.drawn);
        return pass.get();
    }
};

TransportPasses::TransportPasses(Context& context, const Config& config, const Quality& quality,
                                 const Geometry& geometry, Pages* pages)
    : state(std::make_unique<State>(context, config, quality, geometry, pages)) {
    resize({config.width, config.height});
}

TransportPasses::~TransportPasses() = default;

const Image& TransportPasses::display() const {
    return state->window->color;
}

void TransportPasses::resize(VkExtent2D extent) {
    auto& p = *state;
    const auto limit = maxExtent(p.context);
    if (!extent.width || !extent.height || extent.width > limit || extent.height > limit)
        throw std::invalid_argument("Invalid Vulkan camera size");
    const RenderTarget shape{extent.width, extent.height};
    if (p.window && p.window->shape == shape)
        return;
    p.context.wait();
    auto next = std::make_unique<State::Camera>(p, shape, true);
    p.context.resize(extent.width, extent.height);
    if (p.mapping && p.window)
        p.mapping->forget(0);
    p.window = std::move(next);
}

void TransportPasses::setTargets(std::span<const RenderTarget> targets, const Geometry& geometry) {
    auto& p = *state;
    detail::validateTargets(targets, geometry.maps.size(), maxExtent(p.context));
    // Bound the complete group before creating the first attachment. Each
    // sample has two RGBA16F surfaces and depth, followed by two histories
    // and a single-sample output per pixel.
    uint64_t bytes = 0;
    for (const auto& target : targets)
        bytes += uint64_t(target.width) * target.height * (20u * unsigned(p.samples) + 20u);
    if (bytes > (uint64_t(768) << 20))
        throw std::length_error("HDR render targets exceed 768 MiB. Reduce their size, count or samples");
    if (std::ranges::equal(targets, p.feeds.cameras, {}, {}, &State::Camera::shape))
        return;
    p.context.wait();
    State::Feeds next;
    next.drawn.resize(targets.size());
    std::vector<VkImageView> monitors(geometry.maps.size());
    bool any = false;
    for (const auto& target : targets) {
        auto& camera = next.cameras.emplace_back(std::make_unique<State::Camera>(p, target, false));
        next.sources.push_back(camera->color.view);
        if (target.material != UINT32_MAX) {
            monitors[target.material] = camera->monitor;
            any = true;
        }
    }
    if (any)
        next.monitors = geometry.bind(p.context, nullptr, {}, monitors);
    if (!next.cameras.empty()) {
        const auto cmd = p.context.begin();
        for (const auto& camera : next.cameras)
            clearSampled(cmd, camera->color, 1);
        p.context.submit();
        p.context.wait();
    }
    if (p.mapping)
        for (unsigned i = 0; i < p.feeds.cameras.size(); ++i)
            p.mapping->forget(i + 1);
    p.feeds = std::move(next);
}

float TransportPasses::beginExposure(unsigned view, float gain, bool cut, const Effects& effects) {
    return state->mapping ? state->mapping->begin(view, gain, cut, effects) : gain;
}

std::optional<ExposureReading> TransportPasses::reading(unsigned view) const {
    return state->mapping ? state->mapping->reading(view) : std::nullopt;
}

bool TransportPasses::contactShadows() const {
    return state->contacts && state->contacts->enabled();
}

unsigned TransportPasses::contactLamps() const {
    return state->contacts ? state->contacts->lamps() : 0;
}

void TransportPasses::render(const render::FramePacket<1>& packet, const detail::Constants& constants,
                             const Lighting&, const Effects& effects, const Geometry& geometry,
                             const Hud* hud, std::span<const uint32_t> lightWords, unsigned view,
                             FrameStats::Totals* stats, bool effectCut,
                             std::span<const uint32_t> shadowWords) {
    auto& p = *state;
    auto& camera = view ? *p.feeds.cameras.at(view - 1) : *p.window;
    const auto extent = camera.color.extent;
    if (packet.view.screen.x != float(extent.width) || packet.view.screen.y != float(extent.height))
        throw std::invalid_argument("Prepare the Vulkan frame at the current camera size");
    auto frame = constants;
    if (!camera.valid)
        frame.temporal.x = 0;
    if (p.atmosphere.view)
        detail::configureAtmosphere(frame, effects);
    if (p.pages)
        frame.reserved[2].x = 1; // Enable the page table lookups in shadow-pages.slang.
    if (p.alternate)
        frame.reserved[3].w = 1;
    if (p.occlusion)
        camera.field.prepare(*p.occlusion, p.context, packet.view, frame, effects, effectCut || !camera.valid,
                             p.reversed, camera.scene.depth, camera.scene.b, p.sceneSet);
    frame.scene.x = float(p.samples);
    const auto contactBytes =
        p.contacts ? p.contacts->prepare(effects, frame, extent, p.reversed, lightWords, shadowWords,
                                         p.context.properties.limits.maxStorageBufferRange)
                   : 0;
    p.writeLights(lightWords, contactBytes);
    if (contactBytes)
        p.contacts->bind(camera.scene.depth, p.local);
    const bool linear = p.mapping && p.mapping->prepare(view, effects, frame, camera.color, camera.history);
    auto* overlay = !view && hud && !hud->empty() ? p.prepareHud(*hud, geometry, linear) : nullptr;
    p.constants.write(&frame, sizeof(frame));

    // Targets with a monitor material never read their own output. A later
    // camera without a monitor material can see all earlier completed feeds.
    const bool monitors = view && camera.shape.material == UINT32_MAX && !p.feeds.monitors.sets.empty();
    const auto& materials = monitors ? p.feeds.monitors.sets : geometry.current();
    const auto& ranges = packet.ranges.empty() ? geometry.draws : packet.ranges;
    const auto cmd = p.context.begin();
    if (!camera.valid)
        clearSampled(cmd, camera.history[1 - camera.write], 0);
    geometry.use(cmd);
    if (p.pages)
        p.pages->encode(cmd, packet, frame, geometry);
    const auto draw = [&](std::span<const unsigned> ids, VkPipelineLayout layout,
                          const State::Sides& programs, FrameStats::Pass* counts) {
        FrameStats::encode(
            ranges, ids, geometry.runs, counts,
            [&](unsigned, unsigned material) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  programs[geometry.twoSided.at(material)]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
                                        &materials.at(material), 0, nullptr);
            },
            [&](unsigned id, unsigned first, unsigned count, unsigned copies) {
                vkCmdDrawIndexed(cmd, count, copies, first, 0, id);
            });
    };

    beginPass(cmd, p.sunPass, p.sun->frame, p.sun->a.extent, {}, true);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.sunLayout, 0, 1, &p.lightSet, 0, nullptr);
    draw(packet.shadows[0], p.sunLayout, p.light, nullptr);
    vkCmdEndRenderPass(cmd);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.sceneLayout, 0, 1, &p.sceneSet, 0,
                            nullptr);
    constexpr VkDeviceSize first = 0;
    vkCmdBindVertexBuffers(cmd, 1, 1, &p.numbers.buffer, &first);
    const detail::Holes cutOut(packet.instances, frame);
    if (contactBytes) {
        p.contacts->begin(cmd, camera.prepass, extent, p.reversed);
        // A per-sample cutout writes its depth only in the full camera pass.
        // There is no matching per-sample depth-only shader for those holes.
        auto* solid = &p.depth.value();
        detail::drawOpaque(
            packet.opaque, cutOut, p.holes ? &p.holes.value() : nullptr, std::optional<State::Sides*>{},
            [&](auto ids, const State::Sides* pair) {
                if (pair)
                    draw(ids, p.sceneLayout, *pair, nullptr);
            },
            nullptr, &solid);
        vkCmdEndRenderPass(cmd);
        p.contacts->encode(cmd, camera.scene.depth);
    }
    beginPass(cmd, contactBytes ? p.afterDepth : p.scenePass, camera.scene.frame, extent, {}, true,
              p.reversed ? 0.f : 1.f);
    const bool inspect = effects.finish.debug == Finish::layers;
    detail::drawOpaque(
        packet.opaque, cutOut, inspect ? p.layers.value() : p.solids, inspect ? p.maskedLayers : p.cutouts,
        [&](auto ids, const State::Sides& pair) {
            draw(ids, p.sceneLayout, pair, stats ? &stats->opaque : nullptr);
        },
        effects.jointFiltering && !inspect ? &p.integrated.value() : nullptr);
    // Same projection test as parallelProjection() in transport.slang.
    const bool parallel = frame.vp[0].w == 0 && frame.vp[1].w == 0 && frame.vp[2].w == 0;
    if (p.sky && !parallel && effects.measurement != Measurement::illuminance &&
        !effects.finish.inspectsSurface()) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.sky);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.skyLayout, 1, 1, &p.skySet, 0,
                                nullptr);
        vkCmdDraw(cmd, 3, 1, p.reversed ? 3 : 0, 0);
    }
    const auto blended = [&](std::span<const unsigned> ids, const State::Sides& pair) {
        draw(ids, p.sceneLayout, pair, stats ? &stats->transparent : nullptr);
    };
    if (inspect)
        blended(packet.transparent, p.layers.value());
    if (p.split)
        vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
    if (inspect) {
        if (p.split && p.lit)
            vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
    } else if (!p.split && p.invalidated) {
        detail::splitEmitters(packet.transparent, std::span(packet.instances), [&](auto ids, bool emitter) {
            blended(ids, emitter ? *p.invalidated : p.blends);
        });
    } else {
        blended(packet.transparent, p.blends);
        if (p.alternate)
            blended(packet.transparent, *p.alternate);
    }
    if (!inspect && p.split && p.lit) {
        // Devices without independentBlend replay only the motion invalidation.
        // The zero/zero blend keeps the depth lane and drops the stale velocity.
        vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
        if (p.alternate)
            blended(packet.transparent, *p.invalidated);
        else
            detail::splitEmitters(packet.transparent, std::span(packet.instances),
                                  [&](auto ids, bool emitter) {
                                      if (emitter)
                                          blended(ids, *p.invalidated);
                                  });
    }
    vkCmdEndRenderPass(cmd);

    if (p.occlusion)
        camera.field.encode(*p.occlusion, cmd, extent);
    if (linear)
        p.mapping->encode(cmd, view, camera.write, camera.sets[camera.write]);
    else {
        beginPass(cmd, view ? p.feedPass : p.outputPass, camera.frames[camera.write], extent, {}, true, -1.f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.resolve);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.resolveLayout, 0, 1,
                                &camera.sets[camera.write], 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        if (p.split)
            vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
    }
    if (overlay)
        overlay->draw(cmd, *hud);
    vkCmdEndRenderPass(cmd);
    if (!view)
        p.context.present(camera.color.image, extent);
    p.context.submit();
    if (linear)
        p.mapping->submitted(view);
    camera.valid = true;
    camera.write ^= 1;
    if (view)
        p.feeds.drawn[view - 1] = 1;
}

void TransportPasses::present(const Hud& hud, glm::vec4 clear, const Geometry& geometry) {
    auto& p = *state;
    auto& window = *p.window;
    p.context.wait();
    if (!hud.empty())
        p.prepareHud(hud, geometry);
    const auto cmd = p.context.begin();
    // The unused history on the write side can be cleared here. The last
    // resolved picture stays on the read side until the next camera draw.
    beginPass(cmd, p.outputPass, window.frames[window.write], window.color.extent, clear, true, -1.f);
    if (p.split)
        vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
    if (!hud.empty())
        p.hud->draw(cmd, hud);
    vkCmdEndRenderPass(cmd);
    p.context.present(window.color.image, window.color.extent);
    p.context.submit();
}
} // namespace engine::gpu::vk
