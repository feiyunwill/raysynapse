// SPDX-License-Identifier: MIT
#include "focus.hpp"
#include "../passes/focus-graph.hpp"
#include "../rhi/storage.hpp"
#include <bit>

namespace engine::gpu::vk {
namespace {
namespace fx = passes::focus;
constexpr auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr auto texture = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr auto store = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr auto filter = VK_DESCRIPTOR_TYPE_SAMPLER;

fx::Binding binding(auto handle, std::uint32_t generation) {
    // Non-dispatchable handles are 64 bits, including on 32-bit Vulkan hosts.
    return {std::bit_cast<std::uint64_t>(handle), generation};
}
} // namespace

struct Focus::Programs {
    struct Kernel {
        SetLayout bindings;
        Layout layout;
        Program pipeline;
    };
    rhi::Session session;
    Sampler edges;
    Pass composite;
    std::array<Kernel, fx::programs.size()> kernels;
};

Focus::Focus(const Context& ctx, const std::filesystem::path& directory) : programs(std::make_unique<Programs>()) {
    const auto device = ctx.device;
    const auto load = [&](std::string program) { return shader(device, directory / (program + ".spv")); };
    programs->edges = sampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    programs->composite = overlayPass(device, hdr);
    for (const auto& step : fx::steps) {
        auto& kernel = programs->kernels[unsigned(step.kernel)];
        if (kernel.pipeline)
            continue; // Repeated occurrences share the pipeline, but have their own sets.
        const VkShaderStageFlags stage = step.composite() ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_COMPUTE_BIT;
        std::vector<Slot> slots{{fx::frameSlot, uniform, stage}, {fx::samplerSlot, filter, stage}};
        for (unsigned i = 0; i < step.reads.size(); ++i)
            slots.push_back({fx::firstRead + i, texture, stage});
        for (unsigned i = 0; i < step.writes.size(); ++i)
            slots.push_back({fx::firstWrite + i, store, stage});
        kernel.bindings = descriptorLayout(device, slots);
        kernel.layout = pipelineLayout(device, {kernel.bindings});
        if (step.composite())
            kernel.pipeline = graphics(ctx, {.pass = programs->composite,
                                             .layout = kernel.layout,
                                             .vs = load(fx::vertex.stem),
                                             .ps = load(step.program().stem),
                                             .mesh = false,
                                             .twoSided = true,
                                             .depth = false,
                                             .blended = true,
                                             .premultiplied = true,
                                             .preserveAlpha = true});
        else
            kernel.pipeline = computePipeline(ctx, kernel.layout, load(step.program().stem));
    }
}

Focus::~Focus() = default;
Focus::Focus(Focus&&) noexcept = default;
Focus& Focus::operator=(Focus&&) noexcept = default;

struct Focus::Camera::State {
    struct Group {
        VkDescriptorSet set{};
        bool bound = false;
    };
    using History = std::array<Image, 2>;
    Programs& programs;
    const Image& picture;
    const unsigned view;
    const std::uint32_t generation;
    const VkImageView targetView;
    const VkExtent2D extent;
    Buffer uniforms;
    std::array<Image, fx::textureCount> images;
    Framebuffer target;
    Pool pool;
    std::array<std::array<Group, std::tuple_size_v<History>>, fx::steps.size()> groups{};
    fx::Schedule schedule;
    VkImageView feedback{};
    std::uint32_t feedbackGeneration{};
    unsigned prepared = graph::none;

    State(Context& ctx, Programs& shared, const Image& scene, const History& history, unsigned slot)
        : programs(shared), picture(scene), view(slot), generation(shared.session.issue(shared.session.domain())),
          targetView(scene.view), extent(scene.extent) {
        const auto device = ctx.device;
        if (!targetView || device != programs.composite.device)
            throw std::invalid_argument("Invalid Vulkan focus target or device");
        uniforms = Buffer(ctx, sizeof(detail::FocusFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        const auto sizes = detail::focusSizes(extent.width, extent.height);
        unsigned sets = 0, reads = 0, writes = 0;
        for (const auto& step : fx::steps) {
            const auto copies = step.usesFeedback() ? unsigned(history.size()) : 1u;
            sets += copies;
            reads += copies * unsigned(step.reads.size());
            writes += copies * unsigned(step.writes.size());
            for (auto destination : step.writes) {
                auto& image = images[unsigned(destination)];
                if (image.image)
                    continue;
                const auto size = fx::extent(destination, sizes, {extent.width, extent.height});
                const auto format = fx::integer(destination) ? VK_FORMAT_R16G16B16A16_UINT : hdr;
                image = Image(ctx, {size.x, size.y}, format, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            }
        }
        target = framebuffer(device, programs.composite, extent, std::array{targetView});
        pool = descriptorPool(device, sets, {{uniform, sets}, {filter, sets}, {texture, reads}, {store, writes}});
        for (const auto& step : fx::steps) {
            auto& variants = groups[step.index];
            const auto& kernel = programs.kernels[unsigned(step.kernel)];
            for (unsigned i = 0; i < history.size(); ++i)
                variants[i].set = i && !step.usesFeedback() ? variants[0].set : allocate(device, pool, kernel.bindings);
        }
    }

    VkImageView imageView(fx::Texture image) const {
        if (image == fx::Texture::picture)
            return picture.view;
        if (image == fx::Texture::feedback)
            return feedback;
        return images[unsigned(image)].view;
    }

    fx::Bindings current() const {
        if (targetView != picture.view || extent.width != picture.extent.width || extent.height != picture.extent.height)
            throw std::invalid_argument("Vulkan focus framebuffer needs a new camera");
        fx::Bindings live;
        live.domain = programs.session.domain();
        live.view = view;
        live.size = {extent.width, extent.height};
        live.constants = binding(uniforms.buffer, generation);
        for (unsigned i = 0; i < fx::textureCount; ++i) {
            const auto image = fx::Texture(i);
            live[image] = binding(imageView(image), image == fx::Texture::feedback ? feedbackGeneration : generation);
        }
        return live;
    }

    void update(VkDevice device, unsigned write) {
        for (const auto& step : fx::steps) {
            auto& group = groups[step.index][step.usesFeedback() ? write : 0];
            if (!group.bound) {
                bindBuffer(device, group.set, fx::frameSlot, uniform, uniforms);
                bindSampler(device, group.set, fx::samplerSlot, programs.edges);
                for (unsigned i = 0; i < step.writes.size(); ++i)
                    bindStorageImage(device, group.set, fx::firstWrite + i, imageView(step.writes[i]));
            }
            for (unsigned i = 0; i < step.reads.size(); ++i)
                if (!group.bound || step.reads[i] == fx::Texture::feedback)
                    bindTexture(device, group.set, fx::firstRead + i, imageView(step.reads[i]));
            group.bound = true;
        }
    }
};

Focus::Camera::Camera(Context& ctx, const Focus& focus, const Image& picture, const std::array<Image, 2>& history)
    : Camera(ctx, focus, picture, history, 0) {}

Focus::Camera::Camera(Context& ctx, const Focus& focus, const Image& picture, const std::array<Image, 2>& history,
                      unsigned view)
    : state(std::make_unique<State>(ctx, *focus.programs, picture, history, view)) {}

Focus::Camera::~Camera() = default;
Focus::Camera::Camera(Camera&&) noexcept = default;

void Focus::Camera::prepare(const detail::FocusFrame& frame, VkDevice device, unsigned write, VkImageView feedback) {
    auto& s = *state;
    s.prepared = graph::none;
    const auto layer = detail::focusSizes(s.extent.width, s.extent.height).layer;
    if (device != s.pool.device || write >= std::tuple_size_v<State::History> || !feedback ||
        frame.size != glm::vec4(s.extent.width, s.extent.height, layer.x, layer.y))
        throw std::invalid_argument("Invalid Vulkan focus bindings or dimensions");
    // The view fence has retired. FSR can replace a history view even when the
    // driver reuses the handle, so issue a new generation for every rebind.
    s.feedback = feedback;
    s.feedbackGeneration = s.programs.session.issue(s.programs.session.domain());
    s.schedule.prepare(s.current());
    s.update(device, write);
    s.uniforms.write(&frame, sizeof(frame));
    s.prepared = write;
}

void Focus::Camera::encode(VkCommandBuffer cmd, unsigned write) const {
    const auto& s = *state;
    if (!cmd || write >= std::tuple_size_v<State::History> || s.prepared != write)
        throw std::invalid_argument("Vulkan focus history was not prepared");
    const auto compute = [&](const fx::Step& step, glm::uvec2 count) {
        const auto& kernel = s.programs.kernels[unsigned(step.kernel)];
        for (auto image : step.writes)
            storageTransition(cmd, s.images[unsigned(image)].image, true);
        dispatch(cmd, kernel.layout, kernel.pipeline, s.groups[step.index][write].set, count.x, count.y);
        for (auto image : step.writes)
            storageTransition(cmd, s.images[unsigned(image)].image, false);
    };
    const auto composite = [&](const fx::Step& step) {
        const auto& kernel = s.programs.kernels[unsigned(step.kernel)];
        beginPass(cmd, s.programs.composite, s.target, s.extent, {}, false, -1.f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, kernel.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, kernel.layout, 0, 1,
                                &s.groups[step.index][write].set, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
    };
    s.schedule.record(s.current(), compute, composite);
}
} // namespace engine::gpu::vk
