// SPDX-License-Identifier: MIT
#include "focus.hpp"

namespace engine::gpu::vk {
namespace {
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto store = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr auto compute = VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
} // namespace

Focus::Focus(const Context& ctx, const std::filesystem::path& directory) {
    const auto device = ctx.device;
    const auto load = [&](std::string program) { return shader(device, directory / (program + ".spv")); };
    const auto kernel = [&](const char* name, unsigned reads, unsigned writes) {
        std::vector<Slot> slots{{0, uniform, compute}, {8, filter, compute}};
        for (unsigned i = 0; i < reads; ++i)
            slots.push_back({1 + i, texture, compute});
        for (unsigned i = 0; i < writes; ++i)
            slots.push_back({6 + i, store, compute});
        Kernel result;
        result.bindings = descriptorLayout(device, slots);
        result.layout = pipelineLayout(device, {result.bindings});
        result.pipeline = computePipeline(ctx, result.layout, load(name));
        return result;
    };
    half = kernel("focus-half", 2, 2);
    level = kernel("focus-level", 1, 1);
    tiles = kernel("focus-tiles", 1, 1);
    spread = kernel("focus-spread", 1, 1);
    gather = kernel("focus-gather", 5, 2);
    edges = sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    composite = overlayPass(device, hdr);
    bindings = descriptorLayout(device, {{0, uniform, fragment},
                                         {1, texture, fragment},
                                         {2, texture, fragment},
                                         {3, texture, fragment},
                                         {4, texture, fragment},
                                         {5, texture, fragment},
                                         {6, texture, fragment},
                                         {8, filter, fragment}});
    layout = pipelineLayout(device, {bindings});
    draw = graphics(ctx, {.pass = composite,
                             .layout = layout,
                             .vs = load("output-vs"),
                             .ps = load("focus-ps"),
                             .mesh = false,
                             .twoSided = true,
                             .depth = false,
                             .blended = true,
                             .premultiplied = true,
                             .preserveAlpha = true});
}

Focus::Camera::Camera(Context& ctx, const Focus& programs, const Image& picture,
                      const std::array<Image, 2>& history)
    : focus(programs), uniforms(ctx, sizeof(detail::FocusFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
      extent(picture.extent) {
    const auto d = ctx.device;
    const auto sizes = detail::focusSizes(extent.width, extent.height);
    const auto make = [&](glm::uvec2 size, VkFormat format = hdr) {
        return Image(ctx, {size.x, size.y}, format, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    };
    for (unsigned i = 0; i < levels.size(); ++i)
        levels[i] = make(sizes.levels[i]);
    ranges = make(sizes.tiles);
    reach = make(sizes.tiles);
    shares = make(sizes.layer, VK_FORMAT_R16G16B16A16_UINT);
    behind = make(sizes.layer);
    front = make(sizes.layer);
    target = framebuffer(d, focus.composite, extent, std::array{picture.view});

    // The first and last groups each have two versions, one for each history.
    constexpr auto count = detail::focusLevels + 6u;
    pool = descriptorPool(d, count,
                          {{uniform, count}, {filter, count}, {texture, count + 16}, {store, count + 1}});
    const auto group = [&](VkDescriptorSetLayout schema, std::initializer_list<VkImageView> inputs,
                           std::initializer_list<VkImageView> destinations) {
        const auto set = allocate(d, pool, schema);
        bindBuffer(d, set, 0, uniform, uniforms);
        bindSampler(d, set, 8, focus.edges);
        unsigned slot = 1;
        for (auto input : inputs)
            bindTexture(d, set, slot++, input);
        slot = 6;
        for (auto destination : destinations)
            bindStorageImage(d, set, slot++, destination);
        return set;
    };
    for (unsigned i = 0; i < 2; ++i) {
        halves[i] =
            group(focus.half.bindings, {picture.view, history[i].view}, {levels[0].view, shares.view});
        outputs[i] =
            group(focus.bindings,
                  {behind.view, front.view, reach.view, history[i].view, shares.view, levels[0].view}, {});
    }
    for (unsigned i = 1; i < levels.size(); ++i)
        reductions[i - 1] = group(focus.level.bindings, {levels[i - 1].view}, {levels[i].view});
    tiles = group(focus.tiles.bindings, {levels[0].view}, {ranges.view});
    spread = group(focus.spread.bindings, {ranges.view}, {reach.view});
    gather = group(focus.gather.bindings,
                   {levels[0].view, levels[1].view, levels[2].view, levels[3].view, reach.view},
                   {behind.view, front.view});
}

void Focus::Camera::prepare(const detail::FocusFrame& frame, VkDevice device, unsigned write,
                            VkImageView feedback) {
    // FSR and the stock history alternate independently of the focus layers.
    // Rebind after the fence even when a replaced image reused its old handle.
    bindTexture(device, halves[write], 2, feedback);
    bindTexture(device, outputs[write], 4, feedback);
    uniforms.write(&frame, sizeof(frame));
}

void Focus::Camera::encode(VkCommandBuffer cmd, unsigned write) const {
    const auto run = [&](const Kernel& kernel, VkDescriptorSet set, const Image& result, VkImage extra = {}) {
        storageTransition(cmd, result.image, true);
        if (extra)
            storageTransition(cmd, extra, true);
        dispatch(cmd, kernel.layout, kernel.pipeline, set, (result.extent.width + 7) / 8,
                 (result.extent.height + 7) / 8);
        storageTransition(cmd, result.image, false);
        if (extra)
            storageTransition(cmd, extra, false);
    };
    run(focus.half, halves[write], levels[0], shares.image);
    for (unsigned i = 1; i < levels.size(); ++i)
        run(focus.level, reductions[i - 1], levels[i]);
    run(focus.tiles, tiles, ranges);
    run(focus.spread, spread, reach);
    run(focus.gather, gather, behind, front.image);
    beginPass(cmd, focus.composite, target, extent, {}, false, -1.f);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, focus.draw);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, focus.layout, 0, 1, &outputs[write], 0,
                            nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
}
} // namespace engine::gpu::vk
