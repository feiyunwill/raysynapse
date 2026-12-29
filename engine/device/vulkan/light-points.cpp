// SPDX-License-Identifier: MIT
#include "light-points.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
} // namespace

LightPointPass::LightPointPass(Context& ctx, const Config& config, const Quality& quality)
    : device(ctx.device), reverse(quality.reversedDepth) {
    constexpr unsigned flights = Context::maxFlights;
    for (auto& u : uniforms)
        u = Buffer(ctx, sizeof(detail::PointFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    bindings = descriptorLayout(device, {{0, uniform, compute},
                                         {1, texture, compute},
                                         {3, storage, compute},
                                         {7, VK_DESCRIPTOR_TYPE_SAMPLER, compute}});
    layout = pipelineLayout(device, {bindings});
    const auto kernel = [&](std::string pass, bool samplesDepth = true) {
        const auto suffix = samplesDepth && quality.sceneSamples == 4 ? "4.spv" : ".spv";
        const auto file = config.shaderDirectory / ("point-" + pass + suffix);
        return computePipeline(ctx, layout, shader(device, file));
    };
    place = kernel("place");
    if (quality.diffuseGrid)
        probes = kernel("probes");
    if (quality.ambientOcclusion) {
        shade = kernel("shade");
        smooth = kernel("smooth", false);
    }
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    nearest = Sampler::make(device, "Create Vulkan light point depth sampler", vkCreateSampler, &info);
    pool = descriptorPool(device, flights,
                          {{uniform, flights},
                           {texture, flights},
                           {storage, flights},
                           {VK_DESCRIPTOR_TYPE_SAMPLER, flights}});
    for (unsigned k = 0; k < flights; ++k) {
        sets[k] = allocate(device, pool, bindings);
        bindBuffer(device, sets[k], 0, uniform, uniforms[k]);
        bindSampler(device, sets[k], 7, nearest);
    }
}

uint64_t LightPointPass::prepare(const Effects& effects, const detail::Constants& frame, VkExtent2D viewport,
                                 bool target, bool missingDepth, const DiffuseWork& bounce,
                                 unsigned firstByte, uint64_t fullPrefixBytes, uint64_t limit,
                                 unsigned flight) {
    selected = {};
    required = 0;
    activeSlot = flight;
    if (effects.lightPoints != LightPoints::automatic || effects.jointFiltering ||
        effects.finish.debug == Finish::layers)
        return 0;
    const auto [width, height] = viewport;
    const bool field = probes && bounce.rounds;
    const auto occlusion = detail::supportedOcclusion(effects.ambientOcclusion, field);
    const bool traced = occlusion.quality == OcclusionQuality::traced;
    const bool wantsShade = shade && occlusion.enabled && (!traced || detail::pointsCarryRays(width, height));
    // A cutout missing from prepass depth would receive its background's
    // occlusion. Keep the fallback stable as such a surface comes and goes.
    if (wantsShade && missingDepth)
        partialDepth[target] = true;
    const bool complete = wantsShade && !partialDepth[target];
    if (!field && !complete)
        return 0;

    // pointOcclusion packs both block counts and the first word into two
    // floats. Reject layouts that could round to the wrong buffer address.
    const auto blocks = detail::pointLayout(width, height);
    const uint64_t bytes =
        uint64_t(blocks.across) * blocks.down * detail::pointLayers * detail::pointWords * 4;
    const uint64_t packed = blocks.across + uint64_t(8192) * blocks.down;
    if (!bytes || firstByte % 4 || firstByte > fullPrefixBytes || fullPrefixBytes > limit ||
        bytes > limit - fullPrefixBytes || blocks.across >= 8192 ||
        double(float(firstByte / 4)) != double(firstByte / 4) || double(float(packed)) != double(packed))
        return 0;
    const auto constants = detail::pointFrame(frame.vp, glm::vec3(frame.eyeTime), width, height, reverse,
                                              field ? bounce.grid / 4 : 0, firstByte / 4, occlusion,
                                              unsigned(frame.direction.w));
    uniforms[flight].write(&constants, sizeof(constants));
    groups = {(blocks.across + 7) / 8, (blocks.down + 7) / 8};
    selected = {.probes = field, .occlusion = complete};
    horizon = complete && !traced;
    required = firstByte + bytes;
    return bytes;
}

void LightPointPass::bind(const Image& depth, const Buffer& lights) {
    if (!required || required > lights.size)
        throw std::logic_error("Vulkan light points require a reserved light buffer tail");
    bindTexture(device, sets[activeSlot], 1, depth.view);
    bindBuffer(device, sets[activeSlot], 3, storage, lights);
}

void LightPointPass::encode(VkCommandBuffer cmd) const {
    if (!required)
        return;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[activeSlot], 0, nullptr);
    const auto run = [&](VkPipeline program, uint32_t layers) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, program);
        vkCmdDispatch(cmd, groups.width, groups.height, layers);
        // The next kernel reads and updates the same points. The completed
        // buffer also feeds traced occlusion and the camera fragment shader.
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             1, &memory, 0, nullptr, 0, nullptr);
    };
    run(place, 1);
    if (selected.probes)
        run(probes, detail::pointLayers);
    if (horizon) {
        run(shade, detail::pointLayers);
        run(smooth, detail::pointLayers);
    }
}
} // namespace engine::gpu::vk
