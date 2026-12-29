// SPDX-License-Identifier: MIT
#include "fog-pass.hpp"
#include "pages.hpp"
#include "weather-pass.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

void publish(VkCommandBuffer cmd, VkPipelineStageFlags next = stage) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, stage, next, 0, 1, &memory, 0, nullptr, 0, nullptr);
}
} // namespace

FogPass::FogPass(Context& ctx, const Config& config, const Quality& quality, VkRenderPass pass,
                 VkPipelineLayout scene, std::span<const Buffer, Context::maxFlights> frames,
                 const Image& normals, const Pages* pages)
    : tile(quality.fogTile), slices(quality.fogSlices), limit(ctx.properties.limits.maxStorageBufferRange) {
    for (auto& c : constants)
        c = Buffer(ctx, sizeof(detail::FogFrame),
                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (quality.environment)
        distant = detail::environmentMean(*quality.environment);
    const auto d = ctx.device;
    pool = descriptorPool(d, 3 * flights,
                          {{uniform, 4 * flights},
                           {texture, 2 * flights},
                           {filter, 2 * flights},
                           {storage, 9 * flights}});
    const auto load = [&](const char* name) {
        const auto prefix = std::string_view(name) == "fog-sky-vs.spv" ? ""
                            : quality.weather                          ? "weather-"
                            : quality.openSky                          ? "sky-"
                                                                       : "";
        return shader(d, config.shaderDirectory / (std::string(prefix) + name));
    };
    const auto make = [&](Kernel& kernel, const char* name, std::span<const Slot> slots) {
        kernel.bindings = descriptorLayout(d, slots);
        kernel.layout = pipelineLayout(d, {kernel.bindings});
        kernel.program = computePipeline(ctx, kernel.layout, load(name));
        for (unsigned k = 0; k < flights; ++k) {
            kernel.sets[k] = allocate(d, pool, kernel.bindings);
            bindBuffer(d, kernel.sets[k], 13, uniform, constants[k]);
        }
    };
    std::vector<Slot> slots{{0, uniform, compute},  {3, texture, compute},  {5, storage, compute},
                            {13, uniform, compute}, {15, storage, compute}, {19, storage, compute}};
    if (pages) {
        slots.reserve(10);
        slots.insert(
            slots.end(),
            {{7, storage, compute}, {8, texture, compute}, {9, filter, compute}, {10, filter, compute}});
    }
    make(inject, pages ? "fog-pages-inject.spv" : "fog-inject.spv", slots);
    for (unsigned k = 0; k < flights; ++k) {
        bindBuffer(d, inject.sets[k], 0, uniform, frames[k]);
        bindTexture(d, inject.sets[k], 3, normals.view);
        if (pages)
            pages->bind(inject.sets[k], k);
    }
    const Slot blend[]{
        {13, uniform, compute}, {14, storage, compute}, {16, storage, compute}, {17, storage, compute}};
    make(temporal, "fog-temporal.spv", blend);
    const Slot sum[]{{13, uniform, compute}, {18, storage, compute}, {19, storage, compute}};
    make(integrate, "fog-integrate.spv", sum);

    const bool split = !ctx.features.independentBlend;
    sky = graphics(ctx, {.pass = pass,
                       .layout = scene,
                       .vs = load("fog-sky-vs.spv"),
                       .ps = load("fog-sky-ps.spv"),
                       .mesh = false,
                       .twoSided = true,
                       .depthWrite = false,
                       .blended = true,
                       .premultiplied = true,
                       .dual = !split,
                       .samples = quality.sceneSamples == 4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT,
                       .compare = VK_COMPARE_OP_EQUAL,
                       .subpass = split ? 1u : 0u});
}

void FogPass::replacePages(const Pages& pages) {
    for (unsigned k = 0; k < flights; ++k)
        pages.bind(inject.sets[k], k);
}

void FogPass::validate(VkExtent2D extent) const {
    const auto grid = detail::fogGrid(extent.width, extent.height, tile, slices);
    constexpr VkDeviceSize header = detail::fogHeaderWords * sizeof(uint32_t);
    if (limit < header || uint64_t(grid.x) * grid.y > (limit - header) / (8ull * grid.z))
        throw std::invalid_argument(
            "Vulkan fog exceeds maxStorageBufferRange. Increase fogTile or reduce fogSlices.");
}

bool FogPass::Camera::prepare(FogPass& pass, Context& ctx, const render::Perspective& camera,
                              VkExtent2D extent, const Lighting& light, const Effects& effects, bool cut,
                              float gain, const Buffer& lights, VkDescriptorSet scene, const Buffer& empty,
                              const WeatherPass* weather, unsigned flight) {
    const auto d = ctx.device;
    const auto& fog = effects.fog;
    activeSlot = flight;
    shares = weather ? weather->shares() : nullptr;
    if ((!fog.enabled() && !(weather && weather->misty())) ||
        effects.measurement == Measurement::illuminance || effects.finish.debug == Finish::layers) {
        bindBuffer(d, scene, 12, storage, weather ? weather->volume() : empty);
        pending.valid = false;
        return false;
    }
    const glm::uvec2 size{extent.width, extent.height};
    const auto shape = detail::fogGrid(size.x, size.y, pass.tile, pass.slices);
    const auto bytes = detail::fogVolumeBytes(shape);
    const auto basis = detail::fogBasis(camera);
    const bool reset = detail::fogCut(memory, cut, size, basis, fog, gain) != 0;
    const auto reserve = [&](VkDeviceSize length) {
        return Buffer(ctx, length, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Buffer::Placement::local);
    };
    const auto volumeBytes = detail::airTable(bytes, {}).bytes;
    if (pass.raw.size < bytes || (!weather && pass.integrated.size < volumeBytes))
        ctx.wait();
    if (pass.raw.size < bytes)
        pass.raw = reserve(bytes);
    if (!weather && pass.integrated.size < volumeBytes)
        pass.integrated = reserve(volumeBytes);
    if (grid != shape) {
        scatter = {};
        stored = false;
        grid = shape;
    }
    // As on the other backends, a view cut on every frame needs no history.
    // Allocate the pair on the first frame that may retain it.
    if (!reset && !scatter[0].buffer)
        scatter = {reserve(bytes), reserve(bytes)};
    const bool history = !reset && stored;
    pending = {true, size, basis, fog, gain};
    pendingFrames = reset ? 0 : frames;
    auto values =
        detail::fogFrame(fog, shape, pass.tile, size, camera, history ? &memory.basis : nullptr,
                         light.ambient + pass.distant * effects.environmentScale,
                         history ? gain / memory.gain : 1.f, pendingFrames, weather ? weather->bits() : 0);
    if (weather)
        values.weather = weather->medium();
    pass.constants[flight].write(&values, sizeof(values));
    bindBuffer(d, pass.inject.sets[flight], 5, storage, lights);
    bindBuffer(d, pass.inject.sets[flight], 15, storage, pass.raw);
    if (scatter[0].buffer) {
        bindBuffer(d, pass.temporal.sets[flight], 14, storage, scatter[1 - write]);
        bindBuffer(d, pass.temporal.sets[flight], 16, storage, pass.raw);
        bindBuffer(d, pass.temporal.sets[flight], 17, storage, scatter[write]);
    }
    bindBuffer(d, pass.integrate.sets[flight], 18, storage, scatter[0].buffer ? scatter[write] : pass.raw);
    const auto& volume = weather ? weather->volume() : pass.integrated;
    // The weather injection variant also reads the air header at 19.
    bindBuffer(d, pass.inject.sets[flight], 19, storage, volume);
    bindBuffer(d, pass.integrate.sets[flight], 19, storage, volume);
    bindBuffer(d, scene, 12, storage, volume);
    return true;
}

void FogPass::Camera::encode(const FogPass& pass, VkCommandBuffer cmd) const {
    const auto run = [&](const Kernel& kernel, unsigned slices) {
        dispatch(cmd, kernel.layout, kernel.program, kernel.sets[activeSlot], (grid.x + 7) / 8,
                 (grid.y + 7) / 8, slices);
    };
    // Order shared raw/integrated storage writes after any prior flight's shader reads.
    VkMemoryBarrier prior{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    prior.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    prior.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, stage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, stage, 0, 1, &prior, 0, nullptr,
                         0, nullptr);
    if (shares)
        AirVolume::ambient(cmd, *shares, pass.constants[activeSlot],
                           {AirVolume::fog, offsetof(detail::FogFrame, ambient), 12}, stage);
    run(pass.inject, grid.z);
    publish(cmd);
    if (scatter[0].buffer) {
        run(pass.temporal, grid.z);
        publish(cmd);
    }
    run(pass.integrate, 1);
    publish(cmd, stage | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
}

void FogPass::Camera::submitted() noexcept {
    memory = pending;
    if (!memory.valid)
        return;
    frames = pendingFrames + 1;
    stored = scatter[0].buffer != VK_NULL_HANDLE;
    if (stored)
        write = 1 - write;
}

void FogPass::background(VkCommandBuffer cmd, bool reversed) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky);
    vkCmdDraw(cmd, 3, 1, reversed ? 3 : 0, 0);
}
} // namespace engine::gpu::vk
