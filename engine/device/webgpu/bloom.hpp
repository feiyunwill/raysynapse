#pragma once
// Bloom pyramid of the WebGPU Pipeline (Finish::bloomFilter pyramid).
// Exists only with Quality::bloomPyramid. Reads a view's linear
// image from the output pass and leaves the sum of every level at half the view's
// size for the display pass. See shaders/bloom.slang and docs/finish.md#bloom-pyramid.

#include "scene-pass.hpp"
#include "../passes/bloom.hpp"
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace engine::webgpu {

class BloomPyramid {
  public:
    using Bloom = gpu::passes::output::Bloom;
    static constexpr unsigned PASSES = Bloom::capacity;
    static constexpr unsigned SOURCES = 3; // The linear image and a view's two histories.

    void create(const Device& device, const wgpu::ShaderModule& downModule, const wgpu::ShaderModule& upModule,
                unsigned slots) {
        using namespace wgpu;
        gpu = device;
        const auto compute = ShaderStage::Compute;
        const auto texture = [&](unsigned id) {
            return BindGroupLayoutEntry{.binding = id, .visibility = compute,
                                        .texture = {.sampleType = TextureSampleType::Float}};
        };
        const std::array entries{
            uniform(0, compute), texture(1), texture(2),
            BindGroupLayoutEntry{.binding = 3, .visibility = compute,
                                 .storageTexture = {.access = StorageTextureAccess::WriteOnly, .format = HDR}},
            BindGroupLayoutEntry{.binding = 4, .visibility = compute, .sampler = {.type = SamplerBindingType::Filtering}}};
        const BindGroupLayoutDescriptor shape{.entryCount = entries.size(), .entries = entries.data()};
        layout = gpu.CreateBindGroupLayout(&shape);
        const PipelineLayoutDescriptor pipelineShape{.bindGroupLayoutCount = 1, .bindGroupLayouts = &layout};
        const auto pipelineLayout = gpu.CreatePipelineLayout(&pipelineShape);
        const ComputePipelineDescriptor downDesc{.label = "Bloom downsample", .layout = pipelineLayout,
                                                 .compute = {.module = downModule, .entryPoint = "bloomDown"}};
        down = gpu.CreateComputePipeline(&downDesc);
        const ComputePipelineDescriptor upDesc{.label = "Bloom upsample", .layout = pipelineLayout,
                                               .compute = {.module = upModule, .entryPoint = "bloomUp"}};
        up = gpu.CreateComputePipeline(&upDesc);
        mirror = mirrored(gpu);
        views.resize(slots);
    }
    [[nodiscard]] bool ready() const { return bool(down); }

    // The sampler both the pyramid and the display pass read it with: linear, mirrored edges.
    static wgpu::Sampler mirrored(const wgpu::Device& device) {
        const wgpu::SamplerDescriptor desc{.addressModeU = wgpu::AddressMode::MirrorRepeat,
                                           .addressModeV = wgpu::AddressMode::MirrorRepeat,
                                           .magFilter = wgpu::FilterMode::Linear,
                                           .minFilter = wgpu::FilterMode::Linear};
        return device.CreateSampler(&desc);
    }

    // Images for a view of this size, made on first use and again when the size or the
    // linear image changes. Returns the sum of every level, at half the view's size.
    const wgpu::TextureView& prepare(const wgpu::Queue& queue, unsigned slot, const wgpu::TextureView& linear,
                                     unsigned width, unsigned height) {
        auto& v = views.at(slot);
        if (!v.plan.matches(width, height)) {
            View next{.plan = Bloom({width, height})};
            const auto steps = next.plan.steps();
            next.images.reserve(steps.size());
            next.groups.reserve(steps.size() - 1);
            const wgpu::BufferDescriptor constants{.label = "Bloom constants",
                                                   .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
                                                   .size = PASSES * 256};
            next.constants = gpu.CreateBuffer(&constants);
            for (const auto& step : steps) {
                next.images.push_back(image(step.to.width, step.to.height, step.up() ? "Bloom sum" : "Bloom level"));
                if (step.source != Bloom::picture)
                    next.groups.push_back(pass(queue, next, step, next.images[step.source].view,
                                               next.images[step.detail].view, next.images.back().view));
            }
            release(slot);
            v = std::move(next);
        }
        // The first pass reads one of a few images in turn. Keep a group for each.
        auto known = std::ranges::find(v.sources, linear.Get(), [](const auto& s) { return s.view.Get(); });
        if (known == v.sources.end()) {
            if (v.sources.size() == SOURCES)
                v.sources.erase(v.sources.begin());
            v.sources.push_back({linear, pass(queue, v, v.plan.steps().front(), linear, linear, v.images.front().view)});
            known = v.sources.end() - 1;
        }
        v.first = known->group;
        return v.images.back().view;
    }
    void release(unsigned slot) {
        auto& v = views.at(slot);
        for (auto& level : v.images)
            level.texture.Destroy();
        if (v.constants)
            v.constants.Destroy();
        v = {};
    }

    void encode(const wgpu::CommandEncoder& encoder, unsigned slot) {
        auto& v = views.at(slot);
        const wgpu::ComputePassDescriptor desc{.label = "Bloom pyramid"};
        auto pass = beginPass(encoder, desc);
        for (const auto& step : v.plan.steps()) {
            const auto groups = step.groups();
            pass.SetPipeline(step.up() ? up : down);
            pass.SetBindGroup(0, step.index ? v.groups[step.index - 1] : v.first);
            pass.DispatchWorkgroups(groups.width, groups.height, 1);
        }
        pass.End();
    }

  private:
    struct Level {
        wgpu::Texture texture;
        wgpu::TextureView view;
    };
    struct Source {
        wgpu::TextureView view;
        wgpu::BindGroup group;
    };
    struct View {
        Bloom plan;
        std::vector<Level> images;
        wgpu::Buffer constants;
        std::vector<Source> sources;
        wgpu::BindGroup first;               // Reads the image of this frame.
        std::vector<wgpu::BindGroup> groups; // The passes after it.
    };
    Level image(unsigned w, unsigned h, const char* label) const {
        const wgpu::TextureDescriptor desc{.label = label,
                                           .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding,
                                           .dimension = wgpu::TextureDimension::e2D,
                                           .size = {w, h, 1},
                                           .format = HDR};
        Level level{gpu.CreateTexture(&desc)};
        level.view = level.texture.CreateView();
        return level;
    }
    wgpu::BindGroup pass(const wgpu::Queue& queue, View& v, const Bloom::Step& step,
                         const wgpu::TextureView& input, const wgpu::TextureView& detail,
                         const wgpu::TextureView& output) {
        const auto constants = step.constants();
        queue.WriteBuffer(v.constants, step.index * 256, constants.data(), sizeof(constants));
        auto slice = bind(0, v.constants);
        slice.offset = step.index * 256;
        slice.size = sizeof(constants);
        const std::array entries{slice, bind(1, input), bind(2, detail), bind(3, output), bind(4, mirror)};
        const wgpu::BindGroupDescriptor desc{.layout = layout, .entryCount = entries.size(), .entries = entries.data()};
        return gpu.CreateBindGroup(&desc);
    }
    Device gpu;
    wgpu::BindGroupLayout layout;
    wgpu::ComputePipeline down, up;
    wgpu::Sampler mirror;
    std::vector<View> views;
};

} // namespace engine::webgpu
