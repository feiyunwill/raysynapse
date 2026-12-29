// SPDX-License-Identifier: MIT
#include "volumes.hpp"
#include "pages.hpp"
#include "../fog.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto target = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto dynamic = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto cs = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto fs = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto vs = VK_SHADER_STAGE_VERTEX_BIT;
constexpr auto stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto pressureFormat = VK_FORMAT_R32G32_SFLOAT;
constexpr auto bendFormat = VK_FORMAT_R16G16_SFLOAT;
constexpr auto depthFormatLayer = VK_FORMAT_R32_SFLOAT;
constexpr unsigned sweeps = 9; // Odd, so the final pressure occupies image zero.
constexpr unsigned turns = 4;
constexpr VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

struct Kernel {
    SetLayout bindings;
    Layout layout;
    Program program;
    void make(VkDevice device, std::span<const Slot> slots) {
        bindings = descriptorLayout(device, slots);
        layout = pipelineLayout(device, {bindings});
    }
};

void publish(VkCommandBuffer cmd, VkPipelineStageFlags next = stage) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, stage | VK_PIPELINE_STAGE_TRANSFER_BIT, next, 0, 1, &memory, 0, nullptr, 0,
                         nullptr);
}

void initialize(VkCommandBuffer cmd, const Image& image, VkImageLayout layout) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = image.image;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange = whole;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = layout;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &barrier);
}

// Keep the alternating sample and storage views of the gas in GENERAL.
// The pressure solver reads one set of cells and writes its neighbour nine
// times per step. Only a compute dependency is needed between sweeps.
void cell(VkDevice device, VkDescriptorSet set, uint32_t slot, const Image& image) {
    const VkDescriptorImageInfo info{VK_NULL_HANDLE, image.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set;
    w.dstBinding = slot;
    w.descriptorCount = 1;
    w.descriptorType = texture;
    w.pImageInfo = &info;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
}

struct Region {
    glm::uvec3 cells{};
    std::array<Image, 2> velocity, gas, pressure, light;
    Image solids, pattern;
    Buffer sums, flames, sparks, upload;
    Pool pool;
    std::array<VkDescriptorSet, 2> advect{}, diverge{}, press{}, fly{}, measure{};
    VkDescriptorSet voxels{}, project{}, settle{}, follow{}, illuminate{}, layer{}, march{}, join{}, streak{};
    unsigned now = 0, pending = 0;
    uint64_t painted = UINT64_MAX, painting = UINT64_MAX;
    bool fresh = true, copy = false;
};

struct Layers {
    VkExtent2D layer{}, view{};
    Image depth, radiance, bend, behind;
    Framebuffer first, haze, smoke, over;
    bool layered = false;
};
} // namespace

struct VolumePass::State {
    Context& context;
    const Pages* pages;
    const Buffer& frameBuffer;
    const Image& normals;
    VkSampleCountFlagBits samples;
    glm::vec3 distant{};
    uint32_t stride, stepStride, viewStride;
    Buffer constants, clearSky;
    const Buffer* shares{};
    Sampler clamp, repeat;
    Pass layerPass, scenePass, marchPass, joinPass;
    Kernel voxels, advect, diverge, pressure, project, fly, measure, settle, follow, illuminate;
    Kernel layer, copy, march, join, streak;
    Pool pool;
    VkDescriptorSet picture{};
    std::vector<Region> regions;
    Layers layers;
    detail::VolumeFrame gas;
    VkExtent2D size{}, scaled{};
    bool advancing = false;

    State(Context& ctx, const Config& config, const Quality& quality, const Pages* shadow,
          const Buffer& frame, const Image& sun)
        : context(ctx), pages(shadow), frameBuffer(frame), normals(sun),
          samples(quality.sceneSamples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT),
          regions(quality.volumes) {
        if (!ctx.features.shaderStorageImageExtendedFormats || !ctx.features.independentBlend ||
            (quality.sceneSamples == 4 && !ctx.features.sampleRateShading))
            throw std::invalid_argument("Vulkan volumes require shaderStorageImageExtendedFormats, "
                                        "independentBlend and sampleRateShading at 4x");
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(ctx.physical, pressureFormat, &properties);
        if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
            throw std::invalid_argument("Vulkan volumes require RG32F storage images");
        if (quality.environment)
            distant = detail::environmentMean(*quality.environment);
        const auto d = ctx.device;
        const uint32_t alignment = uint32_t(ctx.properties.limits.minUniformBufferOffsetAlignment);
        const auto align = [&](uint32_t length) { return (length + alignment - 1) / alignment * alignment; };
        stepStride = align(sizeof(detail::VolumeStep));
        viewStride = align(sizeof(detail::VolumeView));
        stride = viewStride + turns * stepStride;
        constants = Buffer(ctx, VkDeviceSize(stride) * quality.volumes,
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        clamp = sampler(d, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        repeat = sampler(d, VK_SAMPLER_ADDRESS_MODE_REPEAT);
        const std::string airPrefix = quality.weather ? "weather-" : quality.openSky ? "sky-" : "";
        const auto module = [&](const std::string& name, bool inAir = false) {
            return shader(d, config.shaderDirectory / ((inAir ? airPrefix : "") + "volume-" + name + ".spv"));
        };
        const auto program = [&](Kernel& kernel, const char* name, std::initializer_list<Slot> slots) {
            kernel.make(d, slots);
            kernel.program = computePipeline(ctx, kernel.layout, module(name));
        };
        program(voxels, "voxels", {{0, dynamic, cs}, {1, texture, cs}, {2, filter, cs}, {3, target, cs}});
        program(advect, "advect",
                {{0, dynamic, cs},
                 {1, texture, cs},
                 {2, texture, cs},
                 {3, texture, cs},
                 {4, filter, cs},
                 {5, target, cs},
                 {6, target, cs}});
        program(diverge, "diverge",
                {{0, dynamic, cs}, {1, texture, cs}, {2, texture, cs}, {3, texture, cs}, {4, target, cs}});
        program(pressure, "pressure", {{0, dynamic, cs}, {1, texture, cs}, {2, target, cs}});
        program(project, "project", {{0, dynamic, cs}, {1, texture, cs}, {2, texture, cs}, {3, target, cs}});
        program(fly, "sparks",
                {{0, dynamic, cs},
                 {1, texture, cs},
                 {2, texture, cs},
                 {3, texture, cs},
                 {4, filter, cs},
                 {5, storage, cs}});
        program(measure, "measure",
                {{13, uniform, cs}, {14, texture, cs}, {15, filter, cs}, {16, storage, cs}});
        program(settle, "settle", {{13, uniform, cs}, {14, storage, cs}, {15, storage, cs}});
        program(follow, "follow", {{13, uniform, cs}, {14, storage, cs}, {15, storage, cs}});
        std::vector<Slot> lit{{0, uniform, cs},  {3, texture, cs},  {5, storage, cs},
                              {13, uniform, cs}, {14, texture, cs}, {15, filter, cs},
                              {16, storage, cs}, {17, target, cs},  {18, target, cs}};
        lit.reserve(lit.size() + 5);
        if (!airPrefix.empty()) {
            // The light pass reads the stand-alone cloud map, unlike the
            // camera and ray march that read its copy inside the air table.
            constexpr std::array<uint32_t, 16> clear{};
            clearSky = Buffer(ctx, sizeof(clear), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            clearSky.write(clear.data(), sizeof(clear));
            lit.push_back({19, storage, cs});
        }
        if (pages) {
            lit.insert(lit.end(), {{7, storage, cs}, {8, texture, cs}, {9, filter, cs}, {10, filter, cs}});
        }
        illuminate.make(d, lit);
        illuminate.program =
            computePipeline(ctx, illuminate.layout, module(pages ? "light-pages" : "light", true));

        const auto layerTarget = [&](VkFormat format, bool withBend = false) {
            return colorPass(d, VK_FORMAT_UNDEFINED, sampled, format, withBend, VK_SAMPLE_COUNT_1_BIT, false,
                             false, false, false, {.second = bendFormat, .reused = true});
        };
        layerPass = layerTarget(depthFormatLayer);
        scenePass = layerTarget(hdr);
        marchPass = layerTarget(hdr, true);
        joinPass = colorPass(d, VK_FORMAT_UNDEFINED, sampled, hdr, false, samples, false, false, false, false,
                             {.resume = true});
        const auto triangle = module("vs");
        const auto screen = [&](Kernel& kernel, const std::string& name, VkRenderPass pass,
                                std::initializer_list<Slot> slots) {
            kernel.make(d, slots);
            const bool over = pass == joinPass;
            const bool accumulate = pass == marchPass;
            const bool spark = &kernel == &streak;
            const auto sparkVs = spark ? module("spark-vs") : Module{};
            kernel.program = graphics(ctx, {.pass = pass,
                                          .layout = kernel.layout,
                                          .vs = spark ? sparkVs.value : triangle.value,
                                          .ps = module(name, spark || accumulate),
                                          .mesh = false,
                                          .twoSided = true,
                                          .depth = false,
                                          .blended = over || accumulate,
                                          .premultiplied = true,
                                          .dual = accumulate,
                                          .perSample = over && samples == VK_SAMPLE_COUNT_4_BIT && !spark,
                                          .samples = over ? samples : VK_SAMPLE_COUNT_1_BIT,
                                          .volumeMarch = accumulate});
        };
        const std::string four = quality.sceneSamples == 4 ? "4" : "";
        screen(layer, "layer" + four, layerPass, {{13, uniform, fs}, {14, texture, fs}});
        screen(copy, "scene" + four, scenePass, {{14, texture, fs}});
        screen(march, "march", marchPass,
               {{0, uniform, fs},
                {12, storage, fs},
                {13, uniform, fs},
                {14, texture, fs},
                {15, filter, fs},
                {16, texture, fs},
                {17, texture, fs},
                {18, texture, fs},
                {19, texture, fs}});
        screen(join, "join" + four, joinPass,
               {{13, uniform, fs},
                {14, texture, fs},
                {15, filter, fs},
                {16, texture, fs},
                {17, texture, fs},
                {18, texture, fs},
                {19, texture, fs}});
        screen(streak, "spark-ps" + four, joinPass,
               {{0, uniform, fs},
                {12, storage, fs},
                {13, uniform, fs | vs},
                {14, texture, fs},
                {17, texture, fs},
                {20, storage, vs}});
        pool = descriptorPool(d, 1, {{texture, 1}});
        picture = allocate(d, pool, copy.bindings);
    }

    Region create(unsigned index, glm::uvec3 cells) const;
    void paint(Region&, const detail::VolumeJob&, const detail::VolumePlan&) const;
    void resize(VkExtent2D extent, const Image& color);
    void bind(Region&, const detail::VolumeJob&, const Image& depth, const Buffer& air) const;
};

Region VolumePass::State::create(unsigned index, glm::uvec3 cells) const {
    Region s;
    s.cells = cells;
    const auto d = context.device;
    const auto volume = [&](glm::uvec3 n, VkFormat format) {
        return Image(context, {n.x, n.y}, format,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, VK_SAMPLE_COUNT_1_BIT, 0, n.z);
    };
    for (unsigned i = 0; i < 2; ++i) {
        s.velocity[i] = volume(cells, hdr);
        s.gas[i] = volume(cells, hdr);
        s.pressure[i] = volume(cells, pressureFormat);
        s.light[i] = volume((cells + 1u) / 2u, hdr);
    }
    s.solids = volume(cells, hdr);
    const auto data = [&](VkDeviceSize bytes) {
        return Buffer(context, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      Buffer::Placement::local);
    };
    s.sums = data(5 * 8 * 4);
    s.flames = data(10 * 16);
    s.sparks = data(detail::volumeSparkBytes);
    s.pool = descriptorPool(
        d, 19, {{dynamic, 10}, {uniform, 12}, {texture, 41}, {filter, 12}, {storage, 15}, {target, 12}});
    const auto make = [&](const Kernel& kernel, bool stepping = false) {
        const auto set = allocate(d, s.pool, kernel.bindings);
        if (stepping)
            bindBuffer(d, set, 0, dynamic, constants, index * stride + viewStride,
                       sizeof(detail::VolumeStep));
        else
            bindBuffer(d, set, 13, uniform, constants, index * stride, sizeof(detail::VolumeView));
        return set;
    };
    s.voxels = make(voxels, true);
    bindSampler(d, s.voxels, 2, repeat);
    bindStorageImage(d, s.voxels, 3, s.solids.view);
    for (unsigned i = 0; i < 2; ++i) {
        const auto move = s.advect[i] = make(advect, true);
        const auto spark = s.fly[i] = make(fly, true);
        for (const auto set : {move, spark}) {
            cell(d, set, 1, s.velocity[0]);
            cell(d, set, 2, s.gas[i]);
            cell(d, set, 3, s.solids);
            bindSampler(d, set, 4, clamp);
        }
        bindStorageImage(d, move, 5, s.velocity[1].view);
        bindStorageImage(d, move, 6, s.gas[1 - i].view);
        bindBuffer(d, spark, 5, storage, s.sparks);

        const auto field = s.diverge[i] = make(diverge, true);
        cell(d, field, 1, s.velocity[1]);
        cell(d, field, 2, s.gas[1 - i]);
        cell(d, field, 3, s.pressure[0]);
        bindStorageImage(d, field, 4, s.pressure[1].view);
        const auto sweep = s.press[i] = make(pressure, true);
        cell(d, sweep, 1, s.pressure[1 - i]);
        bindStorageImage(d, sweep, 2, s.pressure[i].view);
        const auto total = s.measure[i] = make(measure);
        cell(d, total, 14, s.gas[i]);
        bindSampler(d, total, 15, clamp);
        bindBuffer(d, total, 16, storage, s.sums);
    }
    s.project = make(project, true);
    cell(d, s.project, 1, s.pressure[0]);
    cell(d, s.project, 2, s.velocity[1]);
    bindStorageImage(d, s.project, 3, s.velocity[0].view);
    s.settle = make(settle);
    bindBuffer(d, s.settle, 14, storage, s.sums);
    bindBuffer(d, s.settle, 15, storage, s.flames);
    s.follow = make(follow);
    bindBuffer(d, s.follow, 14, storage, s.flames);
    s.illuminate = make(illuminate);
    bindBuffer(d, s.illuminate, 0, uniform, frameBuffer);
    bindTexture(d, s.illuminate, 3, normals.view);
    bindSampler(d, s.illuminate, 15, clamp);
    bindBuffer(d, s.illuminate, 16, storage, s.flames);
    bindStorageImage(d, s.illuminate, 17, s.light[0].view);
    bindStorageImage(d, s.illuminate, 18, s.light[1].view);
    if (pages)
        pages->bind(s.illuminate);
    s.layer = make(layer);
    s.march = make(march);
    bindBuffer(d, s.march, 0, uniform, frameBuffer);
    bindSampler(d, s.march, 15, clamp);
    cell(d, s.march, 17, s.velocity[0]);
    cell(d, s.march, 18, s.light[0]);
    cell(d, s.march, 19, s.light[1]);
    s.join = make(join);
    bindSampler(d, s.join, 15, clamp);
    s.streak = make(streak);
    bindBuffer(d, s.streak, 0, uniform, frameBuffer);
    bindBuffer(d, s.streak, 20, storage, s.sparks);
    return s;
}

void VolumePass::State::paint(Region& s, const detail::VolumeJob& job, const detail::VolumePlan& plan) const {
    s.copy = false;
    if (!job.voxels || job.steps.empty() || s.painted == plan.patternVersion(job.slot))
        return;
    const auto n = glm::max(plan.patternSize(job.slot), glm::uvec2(1));
    if (s.pattern.extent.width != n.x || s.pattern.extent.height != n.y) {
        s.pattern = Image(context, {n.x, n.y}, VK_FORMAT_R8_UNORM,
                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        bindTexture(context.device, s.voxels, 1, s.pattern.view);
        s.painted = UINT64_MAX;
    }
    const auto& pixels = plan.pattern(job.slot);
    const auto bytes = (std::max)(size_t(1), pixels.size());
    if (s.upload.size < bytes)
        s.upload = Buffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    constexpr uint8_t white = 255;
    s.upload.write(pixels.empty() ? &white : pixels.data(), bytes);
    s.painting = plan.patternVersion(job.slot);
    s.copy = true;
}

void VolumePass::State::resize(VkExtent2D extent, const Image& color) {
    size = extent;
    const auto n = gas.layerScale;
    scaled = {(extent.width + n - 1) / n, (extent.height + n - 1) / n};
    const auto d = context.device;
    if (scaled.width > layers.layer.width || scaled.height > layers.layer.height ||
        size.width > layers.view.width || size.height > layers.view.height) {
        Layers next;
        next.layer = {(std::max)(scaled.width, layers.layer.width),
                      (std::max)(scaled.height, layers.layer.height)};
        next.view = {(std::max)(size.width, layers.view.width), (std::max)(size.height, layers.view.height)};
        constexpr auto use = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        next.depth = Image(context, next.layer, depthFormatLayer, use);
        next.radiance = Image(context, next.layer, hdr, use);
        next.bend = Image(context, next.layer, bendFormat, use);
        next.behind = Image(context, next.view, hdr, use);
        next.first = framebuffer(d, layerPass, next.layer, std::array{next.depth.view});
        next.smoke = framebuffer(d, marchPass, next.layer, std::array{next.radiance.view, next.bend.view});
        next.haze = framebuffer(d, scenePass, next.view, std::array{next.behind.view});
        std::swap(layers, next);
    }
    layers.over = framebuffer(d, joinPass, size, std::array{color.view});
    layers.layered = false;
    bindTexture(d, picture, 14, color.view);
}

void VolumePass::State::bind(Region& s, const detail::VolumeJob& job, const Image& depth,
                             const Buffer& air) const {
    const auto d = context.device;
    const auto& latest = s.gas[s.pending];
    cell(d, s.illuminate, 14, latest);
    bindTexture(d, s.layer, 14, depth.view);
    bindBuffer(d, s.march, 12, storage, air);
    bindTexture(d, s.march, 14, layers.depth.view);
    cell(d, s.march, 16, latest);
    bindTexture(d, s.join, 14, depth.view);
    bindTexture(d, s.join, 16, layers.depth.view);
    bindTexture(d, s.join, 17, layers.radiance.view);
    bindTexture(d, s.join, 18, layers.bend.view);
    // Without heat shimmer the snapshot may never have been written.
    bindTexture(d, s.join, 19, job.view.up.w > 0 ? layers.behind.view : layers.radiance.view);
    bindBuffer(d, s.streak, 12, storage, air);
    bindTexture(d, s.streak, 14, depth.view);
    bindTexture(d, s.streak, 17, layers.radiance.view);
}

VolumePass::VolumePass(Context& ctx, const Config& config, const Quality& quality, const Pages* pages,
                       const Buffer& frame, const Image& normals)
    : state(std::make_unique<State>(ctx, config, quality, pages, frame, normals)) {}
VolumePass::~VolumePass() = default;

void VolumePass::replacePages(const Pages& pages) {
    for (const auto& region : state->regions)
        if (region.illuminate)
            pages.bind(region.illuminate);
    state->pages = &pages;
}
bool VolumePass::advancing() const noexcept {
    return state->advancing;
}
const detail::VolumeFrame& VolumePass::frame() const noexcept {
    return state->gas;
}
uint64_t VolumePass::bytes() const noexcept {
    const auto& p = *state;
    uint64_t sum = uint64_t(p.layers.layer.width) * p.layers.layer.height * 16 +
                   uint64_t(p.layers.view.width) * p.layers.view.height * 8;
    for (const auto& region : p.regions)
        if (region.solids.image)
            sum += detail::volumeBytes(region.cells);
    return sum;
}

void VolumePass::prepare(const VolumeWork& work, const detail::Constants& constants,
                         const render::Perspective& camera, const Lighting& light, const Effects& effects,
                         VkExtent2D extent, const Image& color, const Image& depth, const Buffer& lights,
                         const Buffer& air, bool fogged, const Buffer* cloudShadow,
                         const Buffer* skyShares) try {
    auto& p = *state;
    p.shares = skyShares;
    p.gas.jobs.clear();
    p.advancing = false;
    if (!work.plan || work.plan->empty())
        return;
    if (!work.scene)
        throw std::logic_error("Vulkan volumes need the current scene for transparent draws");
    const bool shown = effects.measurement != Measurement::illuminance && !effects.finish.inspectsSurface();
    work.plan->frame(p.gas,
                     detail::volumeScene(constants, camera, {extent.width, extent.height},
                                         unsigned(p.samples),
                                         light.ambient + p.distant * effects.environmentScale, fogged, shown,
                                         work.plan->reduced()),
                     work.lamps);
    if (p.gas.any())
        p.resize(extent, color);
    p.advancing = p.gas.follows;
    for (const auto& job : p.gas.jobs) {
        auto& s = p.regions.at(job.slot);
        if (s.cells != job.cells)
            s = p.create(job.slot, job.cells);
        if (job.steps.size() > turns)
            throw std::logic_error("Too many Vulkan volume steps");
        const auto at = job.slot * p.stride;
        p.constants.write(&job.view, sizeof(job.view), at);
        for (unsigned i = 0; i < job.steps.size(); ++i)
            p.constants.write(&job.steps[i], sizeof(detail::VolumeStep),
                              at + p.viewStride + i * p.stepStride);
        p.paint(s, job, *work.plan);
        s.pending = s.now ^ (unsigned(job.steps.size()) % 2);
        bindBuffer(p.context.device, s.follow, 15, storage, lights);
        bindBuffer(p.context.device, s.illuminate, 5, storage, lights);
        if (p.clearSky.buffer)
            bindBuffer(p.context.device, s.illuminate, 19, storage, cloudShadow ? *cloudShadow : p.clearSky);
        if (job.visible)
            p.bind(s, job, depth, air);
        p.advancing |= !job.steps.empty() || s.fresh;
    }
} catch (const OutOfMemory&) {
    // Drop the simulation as a whole. A failed partial allocation must not
    // leave one slot at a different resolution from the plan's next step.
    auto& p = *state;
    p.advancing = false;
    p.gas.jobs.clear();
    p.layers = {};
    for (auto& region : p.regions)
        region = {};
    work.plan->shrink("Vulkan ran out of memory for the volume cells or smoke layer");
}

void VolumePass::step(VkCommandBuffer cmd) {
    auto& p = *state;
    for (const auto& job : p.gas.jobs) {
        const auto& s = p.regions[job.slot];
        if (s.fresh) {
            const VkClearColorValue zero{};
            for (const auto* image : {&s.velocity[0], &s.velocity[1], &s.gas[0], &s.gas[1], &s.pressure[0],
                                      &s.pressure[1], &s.solids, &s.light[0], &s.light[1]}) {
                initialize(cmd, *image, VK_IMAGE_LAYOUT_GENERAL);
                vkCmdClearColorImage(cmd, image->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &whole);
            }
            for (const auto* buffer : {&s.sums, &s.flames, &s.sparks})
                vkCmdFillBuffer(cmd, buffer->buffer, 0, VK_WHOLE_SIZE, 0);
        }
        if (s.copy) {
            initialize(cmd, s.pattern, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {s.pattern.extent.width, s.pattern.extent.height, 1};
            vkCmdCopyBufferToImage(cmd, s.upload.buffer, s.pattern.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            VkImageMemoryBarrier ready{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            ready.image = s.pattern.image;
            ready.srcQueueFamilyIndex = ready.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ready.subresourceRange = whole;
            ready.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ready.newLayout = sampled;
            ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, stage, 0, 0, nullptr, 0, nullptr, 1,
                                 &ready);
        }
    }
    publish(cmd);
    const auto run = [&](const Kernel& kernel, VkDescriptorSet set, unsigned turn, glm::uvec3 groups) {
        const auto offset = turn * p.stepStride;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.layout, 0, 1, &set, 1, &offset);
        vkCmdDispatch(cmd, groups.x, groups.y, groups.z);
    };
    // Finish the same kernel for every active simulation before the next
    // dependency. A view can advance up to four fixed steps at once.
    for (unsigned turn = 0; turn < turns; ++turn) {
        const auto over = [&](const Kernel& kernel, auto select) {
            bool bound = false;
            for (const auto& job : p.gas.jobs) {
                if (turn >= job.steps.size() || (&kernel == &p.voxels && !job.voxels))
                    continue;
                if (!bound)
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.program);
                bound = true;
                const auto& s = p.regions[job.slot];
                run(kernel, select(s, s.now ^ (turn & 1u)), turn, job.cells / 4u);
            }
            if (bound)
                publish(cmd);
            return bound;
        };
        if (!turn)
            over(p.voxels, [](const Region& s, unsigned) { return s.voxels; });
        if (!over(p.advect, [](const Region& s, unsigned i) { return s.advect[i]; }))
            break;
        over(p.diverge, [](const Region& s, unsigned i) { return s.diverge[i]; });
        for (unsigned j = 0; j < sweeps; ++j)
            over(p.pressure, [j](const Region& s, unsigned) { return s.press[j & 1u]; });
        over(p.project, [](const Region& s, unsigned) { return s.project; });
    }
    for (const auto& job : p.gas.jobs) {
        if (job.steps.empty())
            continue;
        const auto& s = p.regions[job.slot];
        if (job.view.sparks.x > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.fly.program);
            run(p.fly, s.fly[s.pending], unsigned(job.steps.size() - 1),
                {(unsigned(job.view.sparks.x) + 63) / 64, 1, 1});
        }
        const auto n = (job.cells + 7u) / 8u;
        dispatch(cmd, p.measure.layout, p.measure.program, s.measure[s.pending], n.x, n.y, n.z);
    }
    publish(cmd);
    for (const auto& job : p.gas.jobs)
        if (!job.steps.empty())
            dispatch(cmd, p.settle.layout, p.settle.program, p.regions[job.slot].settle, 1, 1);
    publish(cmd);
    if (p.gas.follows) {
        for (const auto& job : p.gas.jobs) {
            if (job.view.follow.x <= 0)
                continue;
            dispatch(cmd, p.follow.layout, p.follow.program, p.regions[job.slot].follow, 1, 1);
            // More than one fire may target the same lamp.
            publish(cmd);
        }
    }
    publish(cmd, stage | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
}

void VolumePass::shine(VkCommandBuffer cmd) const {
    const auto& p = *state;
    if (p.shares) {
        // The simulation may already have read these uniforms. Insert the
        // sky's current ambient estimate between simulation and lighting.
        vkCmdPipelineBarrier(cmd, stage, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 0,
                             nullptr);
        for (const auto& job : p.gas.jobs) {
            if (!job.visible)
                continue;
            const VkBufferCopy region{
                64, VkDeviceSize(job.slot) * p.stride + offsetof(detail::VolumeView, ambient), 12};
            vkCmdCopyBuffer(cmd, p.shares->buffer, p.constants.buffer, 1, &region);
        }
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             stage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &ready, 0, nullptr, 0, nullptr);
    }
    for (const auto& job : p.gas.jobs) {
        if (!job.visible)
            continue;
        const auto n = (job.cells + 7u) / 8u;
        dispatch(cmd, p.illuminate.layout, p.illuminate.program, p.regions[job.slot].illuminate, n.x, n.y,
                 n.z);
    }
    publish(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
}

void VolumePass::draw(VkCommandBuffer cmd, size_t begin, size_t end) {
    auto& p = *state;
    auto& layer = p.layers;
    const auto& jobs = p.gas.jobs;
    std::vector<detail::VolumeRect> here;
    for (size_t i = begin; i < end; ++i)
        if (jobs[i].visible)
            here.push_back(jobs[i].rect);
    detail::joinRects(here);
    if (here.empty())
        return;
    const auto use = [&](const Kernel& kernel, VkDescriptorSet set) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, kernel.layout, 0, 1, &set, 0, nullptr);
    };
    const auto fill = [&](const detail::VolumeRect& rect) {
        const auto n = rect.high - rect.low;
        const VkRect2D area{{rect.low.x, rect.low.y}, {unsigned(n.x), unsigned(n.y)}};
        vkCmdSetScissor(cmd, 0, 1, &area);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    };
    const int across = int(p.gas.layerScale);
    if (!layer.layered) {
        // Blended surfaces do not write depth, so all groups in this view
        // can use the same near/far checkerboard of the underlying surfaces.
        std::vector<detail::VolumeRect> all;
        for (const auto& job : jobs)
            if (job.visible)
                all.push_back(job.rect);
        detail::joinRects(all);
        beginPass(cmd, p.layerPass, layer.first, p.scaled, {}, false, -1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layer.program);
        use(p.layer, p.regions[jobs[begin].slot].layer);
        for (const auto& rect : all)
            fill(rect.over(across));
        vkCmdEndRenderPass(cmd);
        layer.layered = true;
    }
    // March back to front into light and transmittance, accumulating the
    // heat offset separately. This group is composited before the next glass.
    size_t speaker = begin;
    bool haze = false;
    beginPass(cmd, p.marchPass, layer.smoke, p.scaled, {0, 0, 0, 1}, true, -1);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.march.program);
    for (size_t i = begin; i < end; ++i) {
        const auto& job = jobs[i];
        if (!job.visible)
            continue;
        if (!haze || job.view.up.w > 0)
            speaker = i;
        haze |= job.view.up.w > 0;
        use(p.march, p.regions[job.slot].march);
        fill(job.rect.over(across));
    }
    vkCmdEndRenderPass(cmd);
    if (haze) {
        beginPass(cmd, p.scenePass, layer.haze, p.size, {}, false, -1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.copy.program);
        use(p.copy, p.picture);
        const glm::ivec2 bounds{int(p.size.width), int(p.size.height)};
        for (const auto& rect : here)
            fill({glm::max(rect.low - 26, glm::ivec2(0)), glm::min(rect.high + 26, bounds)});
        vkCmdEndRenderPass(cmd);
    }
    beginPass(cmd, p.joinPass, layer.over, p.size, {}, false, -1);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.join.program);
    use(p.join, p.regions[jobs[speaker].slot].join);
    for (const auto& rect : here)
        fill(rect);
    // Sparks may travel beyond the bounding box of the gas.
    const VkRect2D full{{0, 0}, p.size};
    vkCmdSetScissor(cmd, 0, 1, &full);
    for (size_t i = begin; i < end; ++i) {
        const auto& job = jobs[i];
        if (!job.visible || job.view.sparks.x <= 0)
            continue;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.streak.program);
        use(p.streak, p.regions[job.slot].streak);
        vkCmdDraw(cmd, 6, unsigned(job.view.sparks.x), 0, 0);
    }
    vkCmdEndRenderPass(cmd);
}

void VolumePass::submitted() noexcept {
    auto& p = *state;
    for (const auto& job : p.gas.jobs) {
        auto& s = p.regions[job.slot];
        s.now = s.pending;
        s.fresh = false;
        if (s.copy)
            s.painted = s.painting;
    }
}
} // namespace engine::gpu::vk
