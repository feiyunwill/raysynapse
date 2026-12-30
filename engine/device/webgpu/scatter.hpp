#pragma once
// WebGPU attachments and commands for the shared scattering schedule.
#include "../output.hpp"
#include "../scatter.hpp"
#include "scene-pass.hpp"
#include "timing.hpp"
#include <functional>

namespace engine::webgpu {

class ScatterPass {
  public:
    static constexpr unsigned SLOTS = 1 + unsigned(gpu::maxTargets); // Window, then each render target.
    static constexpr auto PIGMENT = wgpu::TextureFormat::RGBA8Unorm;
    // The targets of the camera program: the picture, its motion, the light and its colour.
    static constexpr std::array TARGETS{HDR, HDR, HDR, PIGMENT};
    using Load = std::function<wgpu::ShaderModule(const char*)>;

    void create(const Device& device, const Load& load, unsigned samples) {
        using namespace wgpu;
        gpu = device;
        count = samples;
        constexpr std::uint64_t stride = 2304; // sizeof(ScatterFrame) at a legal offset.
        static_assert(stride >= sizeof(gpu::detail::ScatterFrame) && stride % 256 == 0);
        for (auto& view : views) {
            const BufferDescriptor desc{.usage = BufferUsage::Uniform | BufferUsage::CopyDst, .size = stride};
            view.constants = gpu.CreateBuffer(&desc);
        }
        const SamplerDescriptor linear{.magFilter = FilterMode::Linear, .minFilter = FilterMode::Linear,
                                       .mipmapFilter = MipmapFilterMode::Linear};
        smooth = gpu.CreateSampler(&linear);
        const auto each = [&](unsigned binding) {
            return BindGroupLayoutEntry{
                .binding = binding, .visibility = FRAGMENT,
                .texture = {.sampleType = TextureSampleType::UnfilterableFloat, .multisampled = samples > 1}};
        };
        // Each step reads what the one before wrote, so it cannot share a group with its own target.
        const std::array entries{uniform(0, FRAGMENT), each(1), each(2), each(3), sampled(4), sampled(5), sampler(6)};
        const auto vertex = load("scatter-vs");
        using gpu::passes::scatter::Kernel;
        const auto program = [&](Kernel kernel, std::span<const BindGroupLayoutEntry> bindings) {
            const auto step = unsigned(kernel);
            const auto [name, entry, perSample, add] = gpu::passes::scatter::programs[step];
            const BindGroupLayoutDescriptor shape{.entryCount = bindings.size(), .entries = bindings.data()};
            layouts[step] = gpu.CreateBindGroupLayout(&shape);
            const PipelineLayoutDescriptor whole{.bindGroupLayoutCount = 1, .bindGroupLayouts = &layouts[step]};
            const auto module = load((std::string(name) + (perSample && samples > 1 ? "4-ps" : "-ps")).c_str());
            const BlendState sum{.color = {BlendOperation::Add, BlendFactor::One, BlendFactor::One},
                                 .alpha = {BlendOperation::Add, BlendFactor::Zero, BlendFactor::One}};
            const ColorTargetState target{.format = HDR, .blend = add ? &sum : nullptr};
            const FragmentState fragment{.module = module, .entryPoint = entry, .targetCount = 1, .targets = &target};
            const RenderPipelineDescriptor desc{.label = "Scattered light",
                                                .layout = gpu.CreatePipelineLayout(&whole),
                                                .vertex = {.module = vertex, .entryPoint = "vsScatter"},
                                                .multisample = {.count = add ? samples : 1},
                                                .fragment = &fragment};
            steps[step] = gpu.CreateRenderPipeline(&desc);
        };
        const std::array gather{entries[1], entries[3]};
        program(Kernel::gather, gather);
        const std::array across{entries[0], entries[1], entries[2], entries[4], entries[6]};
        program(Kernel::across, across);
        const std::array along{entries[0], entries[1], entries[2], entries[4], entries[5], entries[6]};
        program(Kernel::along, along);
        const std::array halve{entries[0], entries[4]};
        program(Kernel::halve, halve);
    }
    [[nodiscard]] bool ready() const { return bool(steps.back()); }
    [[nodiscard]] std::uint64_t bytes(unsigned slot) const {
        const auto& v = views.at(slot);
        return v.lit.texture ? gpu::detail::scatterBytes(v.size.width, v.size.height, count) : 0;
    }
    [[nodiscard]] bool fits(unsigned slot, unsigned width, unsigned height) const {
        const auto& v = views.at(slot);
        return v.lit.texture && v.size.width == width && v.size.height == height;
    }
    // Images are made when a view first draws such a surface, and again when it changes size.
    using Make = std::function<Image(wgpu::Extent3D, wgpu::TextureFormat, unsigned levels, unsigned samples)>;
    void reserve(unsigned slot, wgpu::Extent3D size, const Make& make) {
        if (fits(slot, size.width, size.height))
            return;
        auto& v = views.at(slot);
        release(slot);
        v.size = size;
        const glm::uvec2 view(size.width, size.height);
        const wgpu::Extent3D padded{gpu::detail::scatterPadded(view.x, view), gpu::detail::scatterPadded(view.y, view), 1};
        const unsigned levels = gpu::detail::scatterLevels(view);
        v.pigment = make(size, PIGMENT, 1, count);
        for (unsigned i = 0; i < 2; ++i) {
            const auto& all = v.blurs[i] = make(padded, HDR, levels, 1);
            for (unsigned level = 0; level < levels; ++level) {
                const wgpu::TextureViewDescriptor one{.baseMipLevel = level, .mipLevelCount = 1};
                v.levels[i].push_back(all.texture.CreateView(&one));
                if (level)
                    v.halves[i].push_back(group(3, {bind(0, v.constants), bind(4, v.levels[i][level - 1])}));
            }
        }
        const auto describe = [](const Image& image) {
            const auto& t = image.texture;
            if (!t || !image.view)
                throw std::runtime_error("Missing scattering texture or view");
            return gpu::passes::scatter::Image{reinterpret_cast<std::uintptr_t>(t.Get()),
                                                {t.GetWidth(), t.GetHeight()}, t.GetSampleCount(), t.GetMipLevelCount()};
        };
        auto lit = make(size, HDR, 1, count);
        v.storage = {describe(lit), describe(v.pigment), {describe(v.blurs[0]), describe(v.blurs[1])}};
        v.lit = std::move(lit); // Last: with it the slot is complete.
    }
    void release(unsigned slot) {
        auto& v = views.at(slot);
        for (const auto& old : {v.lit.texture, v.pigment.texture, v.blurs[0].texture, v.blurs[1].texture})
            if (old)
                old.Destroy();
        v = {.constants = v.constants, .frame = v.frame};
    }

    // Draws the surfaces with their light apart, then adds what the blur changes to `picture`.
    template <class Draw>
    void encode(const wgpu::Queue& queue, const wgpu::CommandEncoder& encoder, unsigned slot, const Image& picture,
                const Image& motion, const Image& depth, std::span<const glm::vec3> profiles,
                const glm::mat4& viewProjection, glm::uvec2 area, Draw&& draw) {
        auto& v = views.at(slot);
        const auto id = [](const Image& image) {
            return image.view ? reinterpret_cast<std::uintptr_t>(image.texture.Get()) : 0;
        };
        const gpu::passes::scatter::Schedule schedule(
            {id(picture), id(motion), id(depth)}, v.storage, {v.size.width, v.size.height}, area, count);
        if (v.motion.Get() != motion.view.Get()) {
            const auto lit = bind(1, v.lit.view), pigment = bind(2, v.pigment.view), light = bind(4, v.blurs[0].view);
            const auto frame = bind(0, v.constants), linear = bind(6, smooth);
            std::array groups{group(0, {lit, bind(3, motion.view)}), group(1, {frame, lit, pigment, light, linear}),
                              group(2, {frame, lit, pigment, light, bind(5, v.blurs[1].view), linear})};
            if (!groups[0] || !groups[1] || !groups[2])
                throw std::runtime_error("Missing scattering inputs");
            v.groups = std::move(groups);
            v.motion = motion.view;
        }
        v.frame.profiles(profiles);
        v.frame.view(viewProjection, area, {v.size.width, v.size.height});
        queue.WriteBuffer(v.constants, 0, &v.frame, sizeof(v.frame));
        const std::array targets{attachment(picture.view, true), attachment(motion.view, true), attachment(v.lit.view),
                                 attachment(v.pigment.view)};
        const wgpu::RenderPassDepthStencilAttachment z{.view = depth.view, .depthLoadOp = wgpu::LoadOp::Load,
                                                       .depthStoreOp = wgpu::StoreOp::Store, .depthClearValue = 0};
        const wgpu::RenderPassDescriptor desc{.label = "Scattering surfaces", .colorAttachmentCount = targets.size(),
                                              .colorAttachments = targets.data(), .depthStencilAttachment = &z};
        auto surfaces = beginPass(encoder, desc);
        surfaces.SetViewport(0, 0, float(area.x), float(area.y), 0, 1);
        draw(surfaces);
        surfaces.End();
        schedule.record([&](gpu::passes::scatter::Step step) {
            using gpu::passes::scatter::Kernel;
            const auto index = unsigned(step.kernel);
            const auto& inputs = step.kernel == Kernel::halve ? v.halves[step.axis][step.level - 1] : v.groups[index];
            const auto output = step.kernel == Kernel::along ? attachment(picture.view, true)
                                                             : attachment(v.levels[step.axis][step.level]);
            const wgpu::RenderPassDescriptor pass{.label = "Scattered light", .colorAttachmentCount = 1,
                                                  .colorAttachments = &output};
            auto commands = beginPass(encoder, pass);
            commands.SetViewport(0, 0, float(step.viewport.x), float(step.viewport.y), 0, 1);
            commands.SetPipeline(steps[index]);
            commands.SetBindGroup(0, inputs);
            commands.Draw(3);
            commands.End();
        });
    }

  private:
    wgpu::BindGroup group(unsigned step, std::initializer_list<wgpu::BindGroupEntry> entries) const {
        const wgpu::BindGroupDescriptor shape{.layout = layouts[step], .entryCount = entries.size(),
                                              .entries = entries.begin()};
        return gpu.CreateBindGroup(&shape);
    }
    struct View {
        wgpu::Buffer constants;
        gpu::detail::ScatterFrame frame{};
        gpu::passes::scatter::Storage storage{};
        wgpu::Extent3D size{};
        Image lit, pigment;
        std::array<Image, 2> blurs; // The light, then blurred along x. With their smaller copies.
        std::array<std::vector<wgpu::TextureView>, 2> levels;
        std::array<std::vector<wgpu::BindGroup>, 2> halves;
        wgpu::TextureView motion; // The image that the groups read.
        std::array<wgpu::BindGroup, 3> groups;
    };
    Device gpu;
    unsigned count = 1;
    wgpu::Sampler smooth;
    std::array<wgpu::BindGroupLayout, gpu::passes::scatter::programs.size()> layouts;
    std::array<wgpu::RenderPipeline, gpu::passes::scatter::programs.size()> steps;
    std::array<View, SLOTS> views;
};
} // namespace engine::webgpu
