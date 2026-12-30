// SPDX-License-Identifier: MIT
#include "lobes.hpp"
#include "../passes/transparency.hpp"
#include "../lobe-packing.hpp"
#include "../../render/bindings.hpp"
#include <bit>

namespace engine::gpu::vk {
namespace {
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
constexpr auto usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr auto distanceFormat = VK_FORMAT_R16G16_SFLOAT;
constexpr unsigned countMaps = 6;

unsigned mipCount(VkExtent2D extent) {
    return unsigned(std::bit_width((std::max)(extent.width, extent.height)));
}

VkExtent2D mipExtent(VkExtent2D extent, unsigned level) {
    return {(std::max)(1u, extent.width >> level), (std::max)(1u, extent.height >> level)};
}
} // namespace

LobeMaps::LobeMaps(Context& ctx, const render::Scene& scene, const TextureSet& textures, const Config& config,
                   const LobeMaps* previous) {
    const auto d = ctx.device;
    std::array<Slot, countMaps> bindings{};
    for (unsigned i = 0; i < countMaps; ++i)
        bindings[i] = {i, texture, fragment};
    layout = descriptorLayout(d, bindings);
    const auto maps = render::boundLobeMaps(scene);
    if (maps.empty())
        return;
    if (maps.size() > UINT32_MAX / countMaps)
        throw std::invalid_argument("Too many materials for Vulkan lobe descriptors");
    const auto fallback = render::plainLobeMaps(scene);
    const auto source = [&](int id) { return id < 0 ? nullptr : &scene.textures.at(size_t(id)); };
    for (const auto& material : scene.materials) {
        const auto& l = material.lobes;
        if (l.active() && (!detail::packable(source(l.sheenColourMap), source(l.sheenRoughnessMap)) ||
                           !detail::packable(source(l.specularColourMap), source(l.specularMap)))) {
            packed = false;
            break;
        }
    }

    // Keep an upload when both original views survived the edit. The staging
    // batch contains just changed pairs, never downsampled or recompressed.
    std::vector<render::Texture> made;
    std::vector<Pair*> uploads;
    const auto view = [&](int id) { return id < 0 ? VkImageView{} : textures.images.at(size_t(id)).view(); };
    const auto combine = [&](int first, int second, bool coat) -> const Pair* {
        const auto key = std::tuple{coat, first, second};
        auto [where, added] = pairs.try_emplace(key);
        auto& next = where->second;
        if (!added)
            return &next;
        next.first = view(first);
        next.second = view(second);
        if (previous) {
            const auto prior = previous->pairs.find(key);
            if (prior != previous->pairs.end() && prior->second.first == next.first &&
                prior->second.second == next.second)
                next.image = prior->second.image;
        }
        if (!next.image) {
            made.push_back(coat ? detail::packCoatPair(*source(first), *source(second))
                                : detail::packLobePair(source(first), source(second)));
            uploads.push_back(&next);
        }
        return &next;
    };
    struct Map {
        unsigned id{};
        const Pair* pair{};
    };
    std::vector<std::array<Map, countMaps>> rows(maps.size());
    for (size_t m = 0; m < maps.size(); ++m) {
        const auto& l = scene.materials[m].lobes;
        const auto& ids = l.active() ? maps[m] : fallback;
        auto& row = rows[m];
        if (!packed) {
            for (unsigned i = 0; i < countMaps; ++i)
                row[i].id = ids[i];
            coatMapsLimited |=
                l.active() && (l.coatMap >= 0 || l.coatRoughnessMap >= 0 || l.coatNormalMap >= 0);
            continue;
        }
        row[0].id = ids[0];
        row[1].id = ids[1];
        row[2].id = ids[3];
        row[3].id = ids[5];
        row[4].id = ids[6];
        row[5].id = ids[8];
        if (!l.active())
            continue;
        if (l.sheenColourMap != l.sheenRoughnessMap)
            row[1].pair = combine(l.sheenColourMap, l.sheenRoughnessMap, false);
        if (l.specularColourMap != l.specularMap)
            row[3].pair = combine(l.specularColourMap, l.specularMap, false);
        if (l.coatMap < 0)
            row[4].id = ids[7];
        else if (l.coatRoughnessMap >= 0 && l.coatMap != l.coatRoughnessMap) {
            if (detail::coatPackable(source(l.coatMap), source(l.coatRoughnessMap)))
                row[4].pair = combine(l.coatMap, l.coatRoughnessMap, true);
            else {
                coatMapsLimited = true;
                row[4].id = fallback[6];
                row[5].id = fallback[8];
            }
        }
    }
    if (!made.empty()) {
        const TextureSet batch(ctx, std::span<const render::Texture>(made), config);
        for (size_t i = 0; i < uploads.size(); ++i)
            uploads[i]->image = batch.images[i].texture;
    }
    pool = descriptorPool(d, unsigned(rows.size()), {{texture, countMaps * unsigned(rows.size())}});
    sets.reserve(rows.size());
    for (const auto& row : rows) {
        const auto set = allocate(d, pool, layout);
        for (unsigned i = 0; i < countMaps; ++i) {
            const auto& map = row[i];
            bindTexture(d, set, i, map.pair ? map.pair->image->view : textures.images.at(map.id).view());
        }
        sets.push_back(set);
    }
}

SceneCopy::SceneCopy(Context& ctx, const Config& config, const Quality& quality, const Buffer& frame,
                     VkDescriptorSetLayout sceneBindings, VkDescriptorSet scene,
                     std::span<const Slot> sceneSlots, bool behind)
    : device(ctx.device), constants(frame), bindings(sceneBindings), source(scene),
      slots(sceneSlots.begin(), sceneSlots.end()) {
    const auto d = ctx.device;
    const auto vs = shader(d, config.shaderDirectory / "lobes-mip-vs.spv");
    const auto screen = [&](VkRenderPass pass, VkPipelineLayout layout, const std::string& name,
                            bool two = false) {
        const auto ps = shader(d, config.shaderDirectory / (name + "-ps.spv"));
        return graphics(ctx, {.pass = pass,
                            .layout = layout,
                            .vs = vs,
                            .ps = ps,
                            .mesh = false,
                            .twoSided = true,
                            .depth = false,
                            .dual = two});
    };
    const auto renderPass = [&](VkFormat format, bool two = false) {
        return colorPass(d, VK_FORMAT_UNDEFINED, sampled, format, two, VK_SAMPLE_COUNT_1_BIT, false, false,
                         false, false, {.reused = true});
    };
    const std::string ms = quality.sceneSamples == 4 ? "-ms" : "";
    single = renderPass(hdr);
    copyBindings =
        descriptorLayout(d, {{0, uniform, fragment}, {1, texture, fragment}, {3, texture, fragment}});
    copyLayout = pipelineLayout(d, {copyBindings});
    copy = screen(single, copyLayout, "lobes-copy" + ms);
    mipBindings = descriptorLayout(d, {{1, texture, fragment}, {2, uniform, fragment}});
    mipLayout = pipelineLayout(d, {mipBindings});
    mip = screen(single, mipLayout, "lobes-mip");
    if (quality.lobes && quality.screenReflections) {
        dual = renderPass(hdr, true);
        pair = screen(dual, copyLayout, "lobes-pair" + ms, true);
    }
    if (behind) {
        nearPass = renderPass(distanceFormat);
        depthBindings = descriptorLayout(d, {{0, uniform, fragment}, {1, texture, fragment}});
        depthLayout = pipelineLayout(d, {depthBindings});
        depth = screen(nearPass, depthLayout, "behind-depth" + ms);
    }
}

uint64_t SceneCopy::bytes(VkExtent2D extent) const noexcept {
    uint64_t total = depth ? uint64_t(extent.width) * extent.height * 4 : 0;
    for (unsigned i = 0; i < mipCount(extent); ++i) {
        const auto level = mipExtent(extent, i);
        total += uint64_t(level.width) * level.height * 8;
    }
    return total;
}

SceneCopy::Camera::Camera(Context& ctx, const SceneCopy& pass, const Image& color, const Image& motion,
                          const Image& depth, const std::array<Image, 2>& history) {
    const auto d = ctx.device;
    const auto extent = color.extent;
    const unsigned count = mipCount(extent);
    const unsigned copiesOfScene = (pass.depth ? 2u : 1u) * (pass.pair ? 2u : 1u);
    const auto copiedSlots = unsigned(pass.slots.size()) * copiesOfScene;
    pool = descriptorPool(d, count + copiesOfScene + 1,
                          {{uniform, count + copiesOfScene + 1},
                           {texture, count + 2 + copiedSlots},
                           {storage, copiedSlots},
                           {filter, copiedSlots}});
    opaque = Image(ctx, extent, hdr, usage, VK_IMAGE_ASPECT_COLOR_BIT, count);
    levels.resize(count);
    stride = (std::max)(VkDeviceSize(16), ctx.properties.limits.minUniformBufferOffsetAlignment);
    if (count > 1)
        limits = Buffer(ctx, (count - 1) * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    for (unsigned i = 0; i < count; ++i) {
        auto& current = levels[i];
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = opaque.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = hdr;
        info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, i, 1, 0, 1};
        current.view = View::make(d, "Create Vulkan scene copy mip", vkCreateImageView, &info);
        current.frame = framebuffer(d, pass.single, mipExtent(extent, i), std::array{current.view.value});
        if (i) {
            current.set = allocate(d, pool, pass.mipBindings);
            bindTexture(d, current.set, 1, levels[i - 1].view);
            bindBuffer(d, current.set, 2, uniform, limits, (i - 1) * stride, 16);
        } else {
            current.set = allocate(d, pool, pass.copyBindings);
            bindBuffer(d, current.set, 0, uniform, pass.constants);
            bindTexture(d, current.set, 1, color.view);
            bindTexture(d, current.set, 3, motion.view);
        }
    }
    if (pass.pair) {
        for (unsigned i = 0; i < 2; ++i) {
            travel[i] = history[i].view;
            frames[i] = framebuffer(d, pass.dual, extent, std::array{levels[0].view.value, travel[i]});
        }
    }
    if (pass.depth) {
        distance = Image(ctx, extent, distanceFormat, usage);
        measured = framebuffer(d, pass.nearPass, extent, std::array{distance.view});
        measure = allocate(d, pool, pass.depthBindings);
        bindBuffer(d, measure, 0, uniform, pass.constants);
        bindTexture(d, measure, 1, depth.view);
    }
    // Bits select the two optional replacements. Keep distinct sets so an
    // earlier draw still sees its own descriptors when another follows.
    for (unsigned variant = 0; variant < sceneSets.size(); ++variant) {
        const bool glass = (variant & 2) != 0, behind = (variant & 1) != 0;
        if ((glass && !pass.pair) || (behind && !pass.depth))
            continue;
        const auto group = sceneSets[variant] = allocate(d, pool, pass.bindings);
        bindTexture(d, group, 18, opaque.view);
        if (behind)
            bindTexture(d, group, 19, distance.view);
        for (const auto& slot : pass.slots) {
            if (slot.binding == 18 || (behind && slot.binding == 19) || (glass && slot.binding == 14))
                continue;
            VkCopyDescriptorSet c{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
            c.srcSet = pass.source;
            c.dstSet = group;
            c.srcBinding = c.dstBinding = slot.binding;
            c.descriptorCount = 1;
            copies.push_back(c);
        }
    }
}

void SceneCopy::Camera::prepare(const SceneCopy& pass, VkExtent2D viewport, unsigned write, bool reflecting,
                                const Buffer& frame, VkDescriptorSet sceneSet) {
    if (write >= 2)
        throw std::invalid_argument("Invalid Vulkan scene copy history index");
    const rhi::Extent storageSize{opaque.extent.width, opaque.extent.height};
    const passes::transparency::Pyramid chain(storageSize, {viewport.width, viewport.height}, levels.size(),
                                              reflecting && pass.pair ? storageSize : rhi::Extent{});
    index = write;
    paired = chain.paired;
    bindBuffer(pass.device, levels.front().set, 0, uniform, frame);
    if (measure)
        bindBuffer(pass.device, measure, 0, uniform, frame);
    if (paired)
        for (unsigned i = 2; i < sceneSets.size(); ++i)
            if (sceneSets[i])
                bindTexture(pass.device, sceneSets[i], 14, travel[index]);
    for (auto& c : copies)
        c.srcSet = sceneSet;
    vkUpdateDescriptorSets(pass.device, 0, nullptr, unsigned(copies.size()), copies.data());
    // A scaled camera fills only the first part of the target. Clamp every
    // tap to that valid area, including at the odd edges of a reduction.
    if (levels.front().extent.width == viewport.width && levels.front().extent.height == viewport.height)
        return;
    chain.record([&](passes::transparency::Level level) {
        const auto i = level.index;
        if (i) {
            levels[i].extent = {level.extent.width, level.extent.height};
            const std::array<uint32_t, 4> data{level.last};
            limits.write(data.data(), sizeof(data), size_t((i - 1) * stride));
        }
    });
    // Publish the cache key only after every limit write succeeds.
    levels.front().extent = viewport;
}

void SceneCopy::Camera::encode(const SceneCopy& pass, VkCommandBuffer cmd) const {
    const auto draw = [&](VkRenderPass renderPass, VkFramebuffer frame, VkExtent2D extent,
                          VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet group,
                          bool dual = false) {
        beginPass(cmd, renderPass, frame, extent, {}, dual, -1);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &group, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
    };
    const auto& base = levels.front();
    if (paired)
        draw(pass.dual, frames[index], base.extent, pass.pair, pass.copyLayout, base.set, true);
    else
        draw(pass.single, base.frame, base.extent, pass.copy, pass.copyLayout, base.set);
    for (size_t i = 1; i < levels.size(); ++i) {
        const auto& level = levels[i];
        draw(pass.single, level.frame, level.extent, pass.mip, pass.mipLayout, level.set);
    }
    if (pass.depth)
        draw(pass.nearPass, measured, base.extent, pass.depth, pass.depthLayout, measure);
}

VkDescriptorSet SceneCopy::Camera::set(bool glass, bool behind) const {
    const auto result = sceneSets[(glass && paired ? 2u : 0u) + (behind ? 1u : 0u)];
    if (!result)
        throw std::logic_error("Vulkan scene copy missing the requested depth or motion variant");
    return result;
}
} // namespace engine::gpu::vk
