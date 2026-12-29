// SPDX-License-Identifier: MIT
#include "upscaling.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace engine::gpu::vk {
namespace {
namespace graph = upscaling::fsr31;
using R = graph::Resource;
using F = graph::Format;
using K = graph::ExtentKind;
using P = graph::Pass;
using B = graph::BindingKind;
using Extent = upscaling::Extent;
using Tier = UpscaleFormatTier;
constexpr unsigned passCount = std::size(graph::passes);

constexpr unsigned divUp(unsigned n, unsigned d) {
    return (n + d - 1) / d;
}
Extent sizeOf(VkExtent2D size) {
    return {size.width, size.height};
}
std::array<int32_t, 2> ints(Extent size) {
    return {int32_t(size.width), int32_t(size.height)};
}
Extent imageSize(K kind, Extent render, Extent display) {
    if (kind == K::output)
        return display;
    if (kind == K::one)
        return {1, 1};
    const auto divisor = kind == K::half          ? 2u
                         : kind == K::quarter     ? 4u
                         : kind == K::eighth      ? 8u
                         : kind == K::sixtyFourth ? 64u
                                                  : 1u;
    return {std::max(1u, render.width / divisor), std::max(1u, render.height / divisor)};
}
VkFormat imageFormat(F format) {
    switch (format) {
    case F::rgba8Unorm:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case F::rgba16Float:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case F::r32Float:
        return VK_FORMAT_R32_SFLOAT;
    case F::r8Unorm:
        return VK_FORMAT_R8_UNORM;
    case F::rg16Float:
        return VK_FORMAT_R16G16_SFLOAT;
    case F::r16Float:
        return VK_FORMAT_R16_SFLOAT;
    default:
        throw std::logic_error("Invalid FSR storage image format");
    }
}
VkDescriptorType typeOf(B kind) {
    if (kind == B::sampled)
        return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    if (kind == B::storageTexture)
        return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}
bool external(R name) {
    return name == R::color || name == R::motion || name == R::depth || name == R::masks || name == R::result;
}

void validate(const graph::Constants& c) {
    const auto positive = [](float x) { return x > 0 && std::isfinite(x); };
    const auto bounded = [](float x) { return std::abs(x) <= 1; };
    for (float v : c.deviceToViewDepth)
        if (!std::isfinite(v))
            throw std::invalid_argument("Invalid FSR depth constants");
    if (!c.deviceToViewDepth[1] || !c.deviceToViewDepth[2] || !c.deviceToViewDepth[3] ||
        !std::all_of(c.jitter.begin(), c.jitter.end(), bounded) ||
        !std::all_of(c.previousJitter.begin(), c.previousJitter.end(), bounded) ||
        c.motionVectorScale != std::array<float, 2>{1, 1} ||
        c.motionVectorJitterCancellation != std::array<float, 2>{} || !positive(c.tanHalfFov) ||
        !positive(c.jitterPhaseCount) || !positive(c.deltaPreExposure) || !positive(c.viewSpaceToMeters) ||
        !(c.deltaTime >= 0 && c.deltaTime <= 1) || c.reset > 1 || c.invertedDepth > 1 ||
        !std::isfinite(c.frameIndex) || c.frameIndex < 0 || !std::isfinite(c.velocityFactor) ||
        !std::isfinite(c.reactivenessScale) || !std::isfinite(c.shadingChangeScale) ||
        !std::isfinite(c.accumulationAddedPerFrame) || !std::isfinite(c.minDisocclusionAccumulation))
        throw std::invalid_argument("Invalid FSR frame constants");
}

// Build the layout and count descriptor slots from the same manifest as the
// WebGPU graph. Group 1 of the clear pass is intentionally empty.
struct Kernel {
    std::array<SetLayout, 3> groups;
    Layout layout;
    Program pipeline;
};
struct Programs {
    Sampler linear;
    std::array<Kernel, passCount> kernels;
    std::array<uint32_t, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER + 1> counts{};
    Programs(const Context& ctx, const std::filesystem::path& directory, Tier tier) {
        const auto device = ctx.device;
        VkSamplerCreateInfo clamp{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        clamp.addressModeU = clamp.addressModeV = clamp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        clamp.minFilter = clamp.magFilter = VK_FILTER_LINEAR;
        clamp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        clamp.maxLod = VK_LOD_CLAMP_NONE;
        linear = Sampler::make(device, "Create FSR linear clamp sampler", vkCreateSampler, &clamp);
        const auto suffix = tier == Tier::narrow ? "-narrow.spv" : "-wide.spv";
        for (const auto& info : graph::passes) {
            auto& kernel = kernels[unsigned(info.pass)];
            std::array<std::vector<Slot>, 3> slots;
            const auto add = [&](unsigned group, unsigned binding, VkDescriptorType type) {
                slots[group].push_back({binding, type, VK_SHADER_STAGE_COMPUTE_BIT});
                counts[type] += 2; // Two parities of the same view.
            };
            add(0, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            if (info.linearSampler)
                add(0, 1, VK_DESCRIPTOR_TYPE_SAMPLER);
            if (info.reductionConstants)
                add(0, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            for (auto b : info.bindings)
                add(b.group, b.binding, typeOf(b.kind));
            for (unsigned g = 0; g < 3; ++g)
                kernel.groups[g] = descriptorLayout(device, slots[g]);
            kernel.layout = pipelineLayout(device, {kernel.groups[0], kernel.groups[1], kernel.groups[2]});
            kernel.pipeline = computePipeline(
                ctx, kernel.layout, shader(device, directory / (std::string(info.shaderStem) + suffix)));
        }
    }
    Pool pool(VkDevice device) const {
        const auto count = [&](VkDescriptorType type) { return VkDescriptorPoolSize{type, counts[type]}; };
        return descriptorPool(device, 2 * passCount * 3,
                              {count(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), count(VK_DESCRIPTOR_TYPE_SAMPLER),
                               count(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
                               count(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                               count(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)});
    }
};

// All private images are read and written in GENERAL. A compute memory barrier
// publishes each dispatch to the next, including writes through aliased views.
void bindGeneral(VkDevice device, VkDescriptorSet set, const graph::Binding& b, VkImageView view) {
    const VkDescriptorImageInfo image{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = b.binding;
    write.descriptorCount = 1;
    write.descriptorType = typeOf(b.kind);
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}
void publish(VkCommandBuffer cmd, VkPipelineStageFlags stage, VkAccessFlags writes) {
    VkMemoryBarrier access{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    access.srcAccessMask = writes;
    access.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, stage, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &access, 0, nullptr, 0,
                         nullptr);
}

struct Resources {
    struct Owned {
        R name;
        unsigned copy;
        Image image;
        Buffer buffer;
    };
    using Groups = std::array<VkDescriptorSet, 3>;
    VkDevice device;
    Extent render, display, scene{};
    uint64_t bytes;
    Buffer constants, reduction;
    unsigned mipCount;
    std::vector<Owned> owned;
    std::array<View, 3> mipViews;
    Pool pool;
    std::array<std::array<Groups, passCount>, 2> sets{};
    VkImage result{};
    unsigned previous = 0;
    float age = 0, pendingAge = 0;
    bool hadFrame = false, resetPending = true, recorded = false;

    Resources(Context& context, const Programs& programs, Tier tier, Extent r, Extent d)
        : device(context.device), render(r), display(d),
          bytes(upscaling::memory(r, d, tier, false).internalBytes),
          constants(context, sizeof(graph::Constants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
          reduction(context, sizeof(graph::ReductionConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
          mipCount(upscaling::reductionMipCount(r)), pool(programs.pool(device)) {
        const graph::ReductionConstants spd{.mipCount = mipCount,
                                            .numWorkGroups = divUp(r.width, 64) * divUp(r.height, 64),
                                            .renderSize = {r.width, r.height}};
        reduction.write(&spd, sizeof(spd));
        constexpr auto sampled = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        owned.reserve(2 * std::size(graph::resourceInfos));
        owned.push_back({R::exposure, 0, Image(context, {1, 1}, VK_FORMAT_R32_SFLOAT, sampled), {}});
        for (const auto& info : graph::resourceInfos) {
            if (info.resource == R::result || info.resource == R::shadingMip1 ||
                info.resource == R::shadingMip2)
                continue;
            const auto format = tier == Tier::narrow ? info.narrow : info.wide;
            for (unsigned copy = 0; copy < info.copies; ++copy) {
                Owned item{info.resource, copy, {}, {}};
                if (format == F::u32 || format == F::float4) {
                    const auto words = info.extent == K::lockWords     ? divUp(d.width * d.height, 4)
                                       : info.extent == K::renderWords ? r.width * r.height
                                                                       : 4;
                    item.buffer =
                        Buffer(context, 4ull * words,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               Buffer::Placement::local);
                } else {
                    const auto extent = imageSize(info.extent, r, d);
                    const bool chain = info.resource == R::shadingMip0;
                    item.image = Image(context, {extent.width, extent.height}, imageFormat(format),
                                       sampled | VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                       chain ? 3u : 1u);
                    if (chain)
                        makeMips(item.image);
                }
                owned.push_back(std::move(item));
            }
        }
        for (unsigned parity = 0; parity < 2; ++parity) {
            for (const auto& info : graph::passes) {
                const auto index = unsigned(info.pass);
                auto& groups = sets[parity][index];
                for (unsigned g = 0; g < 3; ++g)
                    groups[g] = allocate(device, pool, programs.kernels[index].groups[g]);
                bindBuffer(device, groups[0], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, constants);
                if (info.linearSampler)
                    bindSampler(device, groups[0], 1, programs.linear);
                if (info.reductionConstants)
                    bindBuffer(device, groups[0], 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, reduction);
                for (auto b : info.bindings) {
                    if (external(b.resource))
                        continue;
                    const auto& item = lookup(b.resource, parity);
                    if (item.buffer.buffer)
                        bindBuffer(device, groups[b.group], b.binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   item.buffer);
                    else {
                        VkImageView view = item.image.view;
                        if (b.resource >= R::shadingMip0 && b.resource <= R::shadingMip2)
                            view = mipViews[unsigned(b.resource) - unsigned(R::shadingMip0)];
                        bindGeneral(device, groups[b.group], b, view);
                    }
                }
            }
        }
    }
    void makeMips(const Image& image) {
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = image.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = image.format;
        for (unsigned level = 0; level < mipViews.size(); ++level) {
            info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, 0, 1};
            mipViews[level] = View::make(device, "Create FSR pyramid mip", vkCreateImageView, &info);
        }
    }
    const Owned& lookup(R name, unsigned parity) const {
        unsigned copy = 0;
        switch (name) {
        case R::previousAccumulation:
        case R::previousLuma:
        case R::previousColorHistory:
        case R::previousLumaHistory:
            copy = parity;
            break;
        case R::newAccumulation:
            name = R::previousAccumulation;
            copy = parity ^ 1;
            break;
        case R::currentLuma:
            name = R::previousLuma;
            copy = parity ^ 1;
            break;
        case R::newColorHistory:
            name = R::previousColorHistory;
            copy = parity ^ 1;
            break;
        case R::newLumaHistory:
            name = R::previousLumaHistory;
            copy = parity ^ 1;
            break;
        case R::instability:
            name = R::farthestDepth;
            break;
        case R::shadingPyramid:
        case R::shadingMip1:
        case R::shadingMip2:
            name = R::shadingMip0;
            break;
        default:
            break;
        }
        for (const auto& item : owned)
            if (item.name == name && item.copy == copy)
                return item;
        throw std::logic_error("Missing Vulkan FSR resource");
    }

    void bind(const Image& color, const Image& depth, const Image& motion, const Image& masks,
              const Image& target) {
        const auto size = sizeOf(depth.extent);
        const auto valid = [](const Image& image, Extent expected, VkFormat format) {
            return image.image && image.view && image.format == format && sizeOf(image.extent) == expected;
        };
        if (size.width < render.width || size.height < render.height || !valid(color, render, hdr) ||
            !valid(depth, size, VK_FORMAT_D32_SFLOAT) || !valid(motion, size, hdr) ||
            !valid(masks, size, VK_FORMAT_R8G8_UNORM) || !valid(target, display, hdr) ||
            target.image == color.image || target.image == motion.image)
            throw std::invalid_argument("Invalid Vulkan FSR input or result image");
        for (const auto& parity : sets)
            for (const auto& info : graph::passes)
                for (auto b : info.bindings) {
                    if (!external(b.resource))
                        continue;
                    const auto group = parity[unsigned(info.pass)][b.group];
                    if (b.resource == R::result)
                        bindStorageImage(device, group, b.binding, target.view);
                    else {
                        const auto& input = b.resource == R::color    ? color
                                            : b.resource == R::motion ? motion
                                            : b.resource == R::depth  ? depth
                                                                      : masks;
                        bindTexture(device, group, b.binding, input.view);
                    }
                }
        scene = size;
        result = target.image;
    }

    void begin(VkCommandBuffer cmd, bool resetting) const {
        // Publish camera attachments and any prior history writes. A cut
        // rewrites the previous accumulation, summary and exposure sentinel.
        VkMemoryBarrier access{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        access.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT;
        access.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        std::array<VkImageMemoryBarrier, 2 * std::size(graph::resourceInfos) + 2> images;
        unsigned count = 0;
        const auto discard = [&](VkImage image, VkAccessFlags writes) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.image = image;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.dstAccessMask = writes;
            images[count++] = b;
        };
        discard(result, VK_ACCESS_SHADER_WRITE_BIT);
        if (!hadFrame)
            for (const auto& item : owned)
                if (item.image.image)
                    discard(item.image.image, VK_ACCESS_TRANSFER_WRITE_BIT);
        constexpr auto stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        vkCmdPipelineBarrier(cmd,
                             stages | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             stages, 0, 1, &access, 0, nullptr, count, images.data());
        if (!resetting)
            return;
        // First use initializes every mip. On later cuts FSR retains previous
        // luma and colour even though history contribution is reset.
        for (const auto& item : owned) {
            if (!item.image.image || (hadFrame && item.name != R::lumaSummary &&
                                      !(item.name == R::previousAccumulation && item.copy == previous)))
                continue;
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
            VkClearColorValue value{};
            if (item.name == R::exposure)
                value.float32[0] = 1;
            vkCmdClearColorImage(cmd, item.image.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
        }
        vkCmdUpdateBuffer(cmd, lookup(R::frameInfo, previous).buffer.buffer, 0, sizeof(graph::resetFrameInfo),
                          graph::resetFrameInfo.data());
        publish(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }

    Extent dispatchSize(P pass) const {
        if (pass == P::clear) {
            const auto words =
                std::max(render.width * render.height, divUp(display.width * display.height, 4));
            const auto groups = divUp(words, 256);
            return {std::min(256u, groups), divUp(groups, 256)};
        }
        if (pass == P::lumaGlobal)
            return {1, 1};
        if (pass == P::lumaTile || pass == P::shadingPyramid)
            return {divUp(render.width, 64), divUp(render.height, 64)};
        const auto size = pass == P::accumulate      ? display
                          : pass == P::shadingChange ? imageSize(K::half, render, display)
                                                     : render;
        return {divUp(size.width, 8), divUp(size.height, 8)};
    }

    void encode(VkCommandBuffer cmd, graph::Constants c, const Programs& programs) {
        recorded = false;
        if (!cmd || !result)
            throw std::logic_error("Bind FSR inputs before recording");
        validate(c);
        c.renderSize = c.previousRenderSize = c.maxRenderSize = ints(render);
        c.upscaleSize = c.previousUpscaleSize = c.maxUpscaleSize = ints(display);
        c.sceneAttachmentSize = ints(scene);
        c.downscaleFactor = {float(render.width) / display.width, float(render.height) / display.height};
        c.reset = resetPending || !hadFrame || c.reset;
        c.frameIndex = pendingAge = c.reset ? 0 : age + 1;
        if (!hadFrame)
            c.deltaPreExposure = 1;
        constants.write(&c, sizeof(c));
        begin(cmd, c.reset != 0);
        for (const auto& info : graph::passes) {
            if (info.pass == P::lumaGlobal && mipCount <= 6)
                continue;
            const auto index = unsigned(info.pass);
            const auto& kernel = programs.kernels[index];
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.layout, 0, 3,
                                    sets[previous][index].data(), 0, nullptr);
            const auto groups = dispatchSize(info.pass);
            vkCmdDispatch(cmd, groups.width, groups.height, 1);
            if (info.pass != P::accumulate)
                publish(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        storageTransition(cmd, result, false);
        recorded = true;
    }
};
} // namespace

struct Fsr31::State {
    Context& context;
    Tier tier;
    Programs programs;
    std::unique_ptr<Resources> resources;
    State(Context& ctx, const std::filesystem::path& directory, Tier formatTier)
        : context(ctx), tier(formatTier), programs(ctx, directory, tier) {}
};

upscaling::Limits Fsr31::limits(const Context& context) noexcept {
    const auto& l = context.properties.limits;
    VkPhysicalDeviceMaintenance3Properties memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = &memory;
    vkGetPhysicalDeviceProperties2(context.physical, &properties);
    return {
        .sampledTextures = std::min(l.maxPerStageDescriptorSampledImages, l.maxDescriptorSetSampledImages),
        .storageTextures = std::min(l.maxPerStageDescriptorStorageImages, l.maxDescriptorSetStorageImages),
        .storageBuffers = std::min(l.maxPerStageDescriptorStorageBuffers, l.maxDescriptorSetStorageBuffers),
        .uniformBuffers = std::min(l.maxPerStageDescriptorUniformBuffers, l.maxDescriptorSetUniformBuffers),
        .samplers = std::min(l.maxPerStageDescriptorSamplers, l.maxDescriptorSetSamplers),
        .bindGroups = l.maxBoundDescriptorSets,
        .invocations = l.maxComputeWorkGroupInvocations,
        .workgroupSizeX = l.maxComputeWorkGroupSize[0],
        .workgroupStorage = l.maxComputeSharedMemorySize,
        .textureDimension2D = l.maxImageDimension2D,
        .storageBindingBytes = l.maxStorageBufferRange,
        .bufferBytes = memory.maxMemoryAllocationSize};
}

UpscaleFormatTier Fsr31::supported(const Context& context) noexcept {
    const auto supports = [&](VkFormat format, VkFormatFeatureFlags needed) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(context.physical, format, &properties);
        return (properties.optimalTilingFeatures & needed) == needed;
    };
    constexpr auto storage = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                             VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    constexpr auto filtered = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    constexpr auto blend =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    if (!supports(hdr, storage | filtered | blend) ||
        !supports(VK_FORMAT_R8G8B8A8_UNORM, storage | filtered) || !supports(VK_FORMAT_R32_SFLOAT, storage) ||
        !supports(VK_FORMAT_R8G8_UNORM, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | filtered | blend) ||
        !supports(VK_FORMAT_D32_SFLOAT,
                  VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
        return Tier::none;
    if (context.features.shaderStorageImageExtendedFormats &&
        supports(VK_FORMAT_R8_UNORM, storage | filtered) &&
        supports(VK_FORMAT_R16_SFLOAT, storage | filtered) &&
        supports(VK_FORMAT_R16G16_SFLOAT, storage | filtered))
        return Tier::narrow;
    return Tier::wide;
}

Fsr31::Fsr31(Context& context, const std::filesystem::path& directory, Tier tier) {
    const auto best = supported(context);
    if (best == Tier::none || (tier != Tier::wide && tier != best) ||
        upscaling::portableLimit({64, 64}, {64, 64}, tier, limits(context)))
        throw std::runtime_error("Vulkan FSR 3.1 format tier or compute limits unavailable");
    state = std::make_unique<State>(context, directory, tier);
}
Fsr31::~Fsr31() = default;
void Fsr31::prepare(VkExtent2D render, VkExtent2D display) {
    const auto r = sizeOf(render), d = sizeOf(display);
    auto& resources = state->resources;
    if (resources && resources->render == r && resources->display == d)
        return;
    if (!upscaling::fsrSize(r, d))
        throw std::invalid_argument("Invalid Vulkan FSR 3.1 extents");
    if (const auto failed = upscaling::portableLimit(r, d, state->tier, limits(state->context)))
        throw std::runtime_error(upscaling::limitDetail(*failed, r, d));
    resources = std::make_unique<Resources>(state->context, state->programs, state->tier, r, d);
}
void Fsr31::bindInputs(const Image& color, const Image& depth, const Image& motion, const Image& masks,
                       const Image& result) {
    if (!state->resources)
        throw std::logic_error("Prepare Vulkan FSR before binding inputs");
    state->resources->bind(color, depth, motion, masks, result);
}
void Fsr31::encode(VkCommandBuffer cmd, graph::Constants constants) {
    if (!state->resources)
        throw std::logic_error("Prepare Vulkan FSR before recording");
    state->resources->encode(cmd, constants, state->programs);
}
void Fsr31::submitted() noexcept {
    if (!state->resources || !state->resources->recorded)
        return;
    auto& r = *state->resources;
    r.previous ^= 1;
    r.age = r.pendingAge;
    r.hadFrame = true;
    r.resetPending = r.recorded = false;
}
void Fsr31::reset() noexcept {
    if (state->resources) {
        state->resources->recorded = false;
        state->resources->resetPending = true;
    }
}
uint64_t Fsr31::bytes() const noexcept {
    return state->resources ? state->resources->bytes : 0;
}
} // namespace engine::gpu::vk

// Native staging retains this object with the same symbol on both platforms.
extern "C" const int raysynapse_upscaling = 1;
