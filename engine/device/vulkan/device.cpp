// SPDX-License-Identifier: MIT
#include "geometry.hpp"
#include "capture.hpp"
#include "../../render/encode.hpp"
#include "cull.hpp"
#include "hud.hpp"
#include "pass-timing.hpp"
#include <algorithm>
#include <cstdio>

namespace engine::gpu {
namespace vk {
namespace {
struct Target {
    Image color, depth;
    View albedo;
    Framebuffer frame;
    RenderTarget shape;
    Target(Context& context, VkRenderPass pass, VkFormat depthType, RenderTarget desc, bool display)
        : shape(desc) {
        const VkExtent2D extent{desc.width, desc.height};
        const bool monitor = desc.material != UINT32_MAX;
        color = Image(context, extent, output,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          (display ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : VK_IMAGE_USAGE_SAMPLED_BIT),
                      VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, VK_SAMPLE_COUNT_1_BIT,
                      monitor ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0);
        depth = Image(context, extent, depthType, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT);
        if (monitor) {
            VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            info.image = color.image;
            info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            info.format = VK_FORMAT_R8G8B8A8_SRGB;
            info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            albedo = View::make(context.device, "Create monitor texture view", vkCreateImageView, &info);
        }
        frame = framebuffer(context.device, pass, extent, std::array{color.view, depth.view});
    }
};
struct Views {
    std::vector<Target> feeds;
    std::vector<VkImageView> sources;
    std::vector<uint8_t> drawn;
    Geometry::Bindings monitors;
};
} // namespace
} // namespace vk

struct Device::Impl {
    vk::Context context;
    vk::PassTimer timing{context};
    vk::Geometry geometry;
    Config config;
    VkFormat depth;
    vk::Pass display, sample;
    vk::SetLayout frameLayout;
    vk::Layout layout;
    vk::Buffer constants;
    vk::Sampler wrap;
    vk::Pool pool;
    VkDescriptorSet frame{};
    std::array<vk::Program, 4> pipelines;
    std::unique_ptr<vk::CullPass> culling;
    std::unique_ptr<vk::Target> window;
    vk::Views views;
    std::unique_ptr<vk::HudPass> hud;
    bool rendered = false;
    unsigned recorded = 0;
    DisplayStats stats{};

    Impl(render::Scene& scene, const Config& cfg)
        : context(cfg), geometry(context, scene, cfg), config(cfg), depth(vk::depthFormat(context)) {
        config.vulkanSurface = nullptr;
        const auto d = context.device;
        display = vk::colorPass(d, depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        sample = vk::colorPass(d, depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        frameLayout =
            vk::descriptorLayout(d, {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                                     {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                     {2, VK_DESCRIPTOR_TYPE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT}});
        layout = vk::pipelineLayout(d, {frameLayout, geometry.materials});
        pool = vk::descriptorPool(d, 1,
                                  {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
                                   {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                                   {VK_DESCRIPTOR_TYPE_SAMPLER, 1}});
        constants = vk::Buffer(context, sizeof(Uniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        wrap = vk::sampler(d, VK_SAMPLER_ADDRESS_MODE_REPEAT);
        frame = vk::allocate(d, pool, frameLayout);
        vk::bindBuffer(d, frame, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, constants);
        vk::bindBuffer(d, frame, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, geometry.instances);
        vk::bindSampler(d, frame, 2, wrap);
        const auto vs = vk::shader(d, cfg.shaderDirectory / "forward-vs.spv");
        const auto ps = vk::shader(d, cfg.shaderDirectory / "forward-ps.spv");
        for (unsigned i = 0; i < 4; i++)
            pipelines[i] = vk::graphics(context, {.pass = display,
                                            .layout = layout,
                                            .vs = vs,
                                            .ps = ps,
                                            .twoSided = bool(i & 1),
                                            .blended = bool(i & 2)});
        if (cfg.gpuCulling)
            culling = std::make_unique<vk::CullPass>(context, cfg.shaderDirectory, scene, geometry.instances,
                                                     geometry.draws);
        resize(cfg.width, cfg.height, cfg.offscreenClear);
    }
    ~Impl() {
        try {
            context.wait();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
        }
    }
    void requireClosed() const {
        if (recorded)
            throw std::logic_error("Present the recorded views first");
    }
    void requireViews() const {
        if (config.materialMaps)
            throw std::logic_error("Display targets require Config::materialMaps = false");
    }
    unsigned maxExtent() const {
        const auto& limits = context.properties.limits;
        return std::min({limits.maxImageDimension2D, limits.maxFramebufferWidth, limits.maxFramebufferHeight,
                         limits.maxViewportDimensions[0], limits.maxViewportDimensions[1]});
    }
    void resize(unsigned w, unsigned h, glm::vec4 clear) {
        validateLighting({.clear = clear});
        if (!w || !h || w > maxExtent() || h > maxExtent())
            throw std::invalid_argument("Invalid Vulkan drawable size");
        if (window && w == window->shape.width && h == window->shape.height)
            return;
        context.wait();
        auto next = std::make_unique<vk::Target>(context, display, depth, RenderTarget{w, h}, true);
        context.resize(w, h);
        window = std::move(next);
        config.offscreenClear = clear;
        rendered = false;
    }
    void targets(std::span<const RenderTarget> targets) {
        requireViews();
        requireClosed();
        detail::validateTargets(targets, geometry.maps.size(), maxExtent());
        if (std::ranges::equal(targets, views.feeds, {}, {}, &vk::Target::shape))
            return;
        context.wait();
        vk::Views next;
        next.drawn.resize(targets.size());
        std::vector<VkImageView> monitors(geometry.maps.size());
        bool any = false;
        for (const auto& shape : targets) {
            auto& target = next.feeds.emplace_back(context, sample, depth, shape, false);
            next.sources.push_back(target.color.view);
            if (shape.material != UINT32_MAX) {
                monitors[shape.material] = target.albedo;
                any = true;
            }
        }
        if (any)
            next.monitors = geometry.bind(context, nullptr, config, monitors);
        if (!next.feeds.empty()) {
            // A monitor can be visible before its first draw. The HUD still
            // requires an explicitly rendered image.
            const auto cmd = context.begin();
            for (auto& target : next.feeds) {
                vk::beginPass(cmd, sample, target.frame, target.color.extent, {0, 0, 0, 1});
                vkCmdEndRenderPass(cmd);
            }
            context.submit();
        }
        views = std::move(next);
    }
    void draw(vk::Target& target, bool displayFrame, const render::FramePacket<>& packet,
              const Lighting& light) {
        const auto size = target.color.extent;
        const auto uniforms = makeUniforms(packet, light, size.width, size.height, geometry.draws.size(),
                                           displayFrame && bool(culling));
        context.wait();
        geometry.upload(packet.instances);
        constants.write(&uniforms, sizeof(uniforms));
        std::span<const unsigned> opaque = packet.opaque;
        if (packet.gpuDriven)
            opaque = culling->prepare(packet, geometry.skin.firstDraw());
        const auto cmd = timing.begin();
        if (packet.gpuDriven && culling->indirect()) {
            timing.pass("Cull");
            culling->encode(cmd);
        }
        timing.pass("Forward");
        vk::beginPass(cmd, displayFrame ? display : sample, target.frame, size, light.clear);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &frame, 0, nullptr);
        geometry.use(cmd);
        const auto& materials =
            (!displayFrame && target.shape.material == UINT32_MAX && !views.monitors.sets.empty())
                ? views.monitors.sets
                : geometry.current();
        unsigned previous = UINT32_MAX, material = UINT32_MAX;
        const auto emit = [&](std::span<const unsigned> ids, bool blended, bool indirect) {
            const auto bind = [&](unsigned, unsigned slot) {
                const unsigned program = (blended ? 2u : 0u) + geometry.twoSided[slot];
                if (previous != program) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[program]);
                    previous = program;
                }
                if (material != slot) {
                    material = slot;
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
                                            &materials[slot], 0, nullptr);
                }
            };
            // Indirect draws already correspond one-to-one to the GPU culling plan.
            if (indirect) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    bind(ids[i], geometry.draws[ids[i]].material);
                    culling->draw(cmd, i);
                }
            } else {
                render::encodeInstances(geometry.draws, ids, geometry.runs, bind,
                                        [&](unsigned id, unsigned first, unsigned count, unsigned copies) {
                                            vkCmdDrawIndexed(cmd, count, copies, first, 0, id);
                                        });
            }
        };
        emit(opaque, false, packet.gpuDriven && culling->indirect());
        emit(packet.transparent, true, false);
        vkCmdEndRenderPass(cmd);
        timing.submit(displayFrame ? target.color.image : VK_NULL_HANDLE, size);
        geometry.skin.committed();
        if (displayFrame)
            rendered = true;
    }
    void present(const Hud& overlay, glm::vec4 clear) {
        requireViews();
        validateLighting({.clear = clear});
        context.wait();
        const auto size = window->color.extent;
        if (!overlay.empty()) {
            if (!hud)
                hud = std::make_unique<vk::HudPass>(context, config.shaderDirectory, geometry.textures,
                                                    display);
            hud->prepare(overlay, size, views.sources, views.drawn);
        }
        const auto cmd = timing.begin();
        timing.pass(overlay.empty() ? render::ProfileName("Clear") : render::ProfileName("HUD"));
        vk::beginPass(cmd, display, window->frame, size, clear);
        if (!overlay.empty())
            hud->draw(cmd, overlay);
        vkCmdEndRenderPass(cmd);
        timing.submit(window->color.image, size);
        rendered = true;
        stats = {recorded, overlay.size(), overlay.batches()};
        recorded = 0;
    }
};

Device::Device(render::Scene& scene, const Config& config) {
    initMaps(scene, config.materialMaps);
    impl_ = std::make_unique<Impl>(scene, config);
}
Device::~Device() = default;
std::string Device::adapter() const {
    return impl_->context.properties.deviceName;
}
TextureStats Device::textureStats() const {
    return impl_->geometry.textures.stats;
}
unsigned Device::compiling() const noexcept {
    return 0;
}
void Device::resize(unsigned w, unsigned h) {
    impl_->resize(w, h, impl_->config.offscreenClear);
}
void Device::resize(unsigned w, unsigned h, glm::vec4 hint) {
    impl_->resize(w, h, hint);
}
void Device::render(const render::FramePacket<>& packet, const Lighting& lighting) {
    impl_->requireClosed();
    impl_->draw(*impl_->window, true, packet, lighting);
}
void Device::setTargets(std::span<const RenderTarget> targets) {
    impl_->targets(targets);
}
void Device::renderTo(unsigned id, const render::FramePacket<>& packet, const Lighting& lighting) {
    if (id >= impl_->views.feeds.size())
        throw std::invalid_argument("Render target out of range");
    if (impl_->recorded >= 4 * maxTargets)
        throw std::logic_error("Present before recording more views");
    impl_->draw(impl_->views.feeds[id], false, packet, lighting);
    impl_->views.drawn[id] = 1;
    ++impl_->recorded;
}
void Device::present(const Hud& hud, glm::vec4 clear) {
    impl_->present(hud, clear);
}
DisplayStats Device::displayStats() const {
    return impl_->stats;
}
void Device::setMaterialMaps(std::span<const MaterialMap> maps) {
    prepareMaps(maps);
    auto& g = impl_->geometry;
    impl_->context.wait();
    if (maps.empty())
        g.edited = {};
    else {
        const detail::MapSet plan(g.maps.size(), maps);
        g.edited = g.bind(impl_->context, &plan, impl_->config);
    }
}
void Device::capture(const std::filesystem::path& path) const {
    if (!impl_->rendered)
        throw std::logic_error("Render a frame before Vulkan capture");
    vk::capture(impl_->context, impl_->window->color, path);
}
render::CompressionSupport compressionSupport(const Config& config) {
    auto request = config;
    request.window = nullptr;
    request.vulkanSurface = nullptr;
    const vk::Context context(request);
    auto result = vk::support(context);
    result.forceUncompressed = config.forceUncompressedTextures;
    return result;
}
} // namespace engine::gpu
