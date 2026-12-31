#pragma once
// The farthest depth of every square of a picture on WebGPU, one for each view. What it is for:
// ../depth-pyramid.hpp. Program: ../shaders/depth-pyramid.slang. Mirrors d3d12/depth-pyramid.hpp.

#include "asked.hpp"
#include "compute.hpp"
#include "scene-pass.hpp"
#include "../depth-pyramid.hpp"
#include "../hud.hpp"
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace engine::webgpu {

class DepthPyramid {
  public:
    static constexpr unsigned SLOTS = 1 + unsigned(gpu::maxTargets); // Window, then each render target.
    // Enough for reserve(), ahead of the programs.
    void open(const Device& device) {
        gpu = device;
        eyes.resize(SLOTS);
    }
    // `one` and `four`: the samples of the depth it will see.
    void create(const Device& device, const ComputePrograms::Load& load, bool one, bool four, bool later) {
        using namespace wgpu;
        open(device);
        programs.begin(device, later);
        const auto compute = ShaderStage::Compute;
        const BindGroupLayoutEntry written{.binding = 1, .visibility = compute, .buffer = {.type = BufferBindingType::Storage}};
        auto level = uniform(3, compute);
        level.buffer.hasDynamicOffset = true;
        level.buffer.minBindingSize = 16;
        const char* const label = "Depth pyramid";
        const char* const entry = "depthPyramid";
        covers = programs.kind({uniform(0, compute), written, level});
        programs.add(reduce, label, load("depth-pyramid-reduce"), covers, entry);
        for (const bool several : {false, true})
            if (several ? four : one) {
                first[several].kind = programs.kind(
                    {uniform(0, compute), written,
                     {.binding = 2, .visibility = compute, .texture = {.sampleType = TextureSampleType::UnfilterableFloat, .multisampled = several}}});
                programs.add(first[several].program, label, load(several ? "depth-pyramid4" : "depth-pyramid"), first[several].kind, entry);
            }
    }
    // A prepared alternate raster profile needs only a new first-depth kernel.
    // Keep the reduction program, view buffers and currently usable sample
    // kernel alive while the browser prepares the other one in the background.
    [[nodiscard]] bool add(const ComputePrograms::Load& load, unsigned samples, bool later) {
        using namespace wgpu;
        if (!programs.arrived())
            return false;
        auto& next = first[samples > 1];
        if (next.program)
            return true;
        if (!next.kind.layout) {
            additionalSamples = samples;
            additional.begin(gpu, later);
            const auto compute = ShaderStage::Compute;
            next.kind = additional.kind(
                {uniform(0, compute),
                 {.binding = 1, .visibility = compute, .buffer = {.type = BufferBindingType::Storage}},
                 {.binding = 2, .visibility = compute,
                  .texture = {.sampleType = TextureSampleType::UnfilterableFloat, .multisampled = samples > 1}}});
            additional.add(next.program, "Depth pyramid", load(samples > 1 ? "depth-pyramid4" : "depth-pyramid"),
                           next.kind, "depthPyramid");
        }
        return additional.arrived();
    }
    [[nodiscard]] std::string additionFault() const { return additional.fault(); }
    // A changed request may retry a rejected optional kernel. Its failed
    // layout is independent of the sample kernel that still draws the view.
    void retryAddition() {
        if (additional.fault().empty())
            return;
        first[additionalSamples > 1] = {};
        additional.begin(gpu, false);
        additionalSamples = 0;
    }
    [[nodiscard]] bool ready() const { return bool(covers.layout); }
    [[nodiscard]] bool arrived() { return programs.arrived() && additional.arrived(); }
    [[nodiscard]] std::uint64_t bytes() const {
        std::uint64_t all = 0;
        for (const auto& eye : eyes)
            all += eye.texels.size();
        return all;
    }
    // Before a frame of a view: whether there is memory for a picture of this size. A window that somebody drags asks for
    // half as much again, so that its next sizes need no other buffer. A smaller one keeps what it has.
    [[nodiscard]] Fit reserve(unsigned slot, glm::uvec2 pixels) {
        using wgpu::BufferUsage;
        auto& eye = eyes.at(slot);
        if (eye.pixels == pixels)
            return Fit::yes;
        const auto bytes = 4ull * gpu::pyramid::Pyramid(pixels).texels;
        const auto fit = fits(gpu, "Depth bounds", {{eye.texels, bytes, BufferUsage::Storage, eye.texels ? bytes / 8 * 12 : 0},
                                                    {eye.constants, sizeof(gpu::pyramid::Constants), BufferUsage::Uniform | BufferUsage::CopyDst},
                                                    {levels, 256 * gpu::pyramid::MIPS, BufferUsage::Uniform | BufferUsage::CopyDst}});
        if (fit != Fit::yes)
            return fit;
        if (levels.take(gpu)) {
            std::vector<unsigned> numbers(64 * gpu::pyramid::MIPS);
            for (unsigned i = 0; i < gpu::pyramid::MIPS; ++i)
                numbers[64 * i] = i;
            gpu.GetQueue().WriteBuffer(levels, 0, numbers.data(), numbers.size() * 4);
        }
        const bool longer = eye.texels.take(gpu);
        if (eye.constants.take(gpu) || longer)
            eye.cover = eye.look = nullptr;
        return fit;
    }
    // Something changed that may leave more memory.
    void retry() {
        for (auto& eye : eyes)
            eye.texels.retry(), eye.constants.retry();
        levels.retry();
    }
    // Whether a view has one, maybe of an older size. Without that nothing can test against it.
    [[nodiscard]] bool has(unsigned slot) const { return bool(eyes.at(slot).texels); }
    [[nodiscard]] bool any() const { return std::ranges::any_of(eyes, [](const auto& eye) { return bool(eye.texels); }); }
    // Once for each frame of a view that has one, before anything reads it. `vp` is the camera of this frame. Where reserve()
    // had no yes, `room` is false. Nothing is hidden then, and cover() must not run.
    gpu::pyramid::Seen begin(const wgpu::Queue& queue, unsigned slot, glm::uvec2 pixels, bool reversed, const glm::mat4& vp, bool cut, bool room) {
        auto& eye = eyes.at(slot);
        if (eye.pixels != pixels) {
            if (room) {
                eye.shape = gpu::pyramid::Pyramid(pixels);
                eye.pixels = pixels;
                const gpu::pyramid::Constants constants{{glm::vec2(pixels), reversed ? 1.f : 0.f, 0}, eye.shape.mips};
                queue.WriteBuffer(eye.constants, 0, &constants, sizeof(constants));
            }
            cut = true;
        }
        return {eye.shape.mips, std::exchange(eye.before, vp), cut, std::exchange(eye.covered, false) && !cut};
    }
    // Look at the depth that this view has now.
    void cover(const wgpu::CommandEncoder& encoder, unsigned slot, const wgpu::TextureView& depth, const auto& schedule) {
        auto& eye = eyes.at(slot);
        const auto& look = first[schedule.four];
        if (!eye.look || eye.depth.Get() != depth.Get()) {
            eye.depth = depth;
            eye.look = programs.group(look.kind, {bind(0, eye.constants), bind(1, eye.texels), bind(2, depth)});
        }
        if (!eye.cover) {
            auto level = bind(3, levels);
            level.size = 16;
            eye.cover = programs.group(covers, {bind(0, eye.constants), bind(1, eye.texels), level});
        }
        eye.covered = true;
        const wgpu::ComputePassDescriptor label{.label = "Depth pyramid"};
        auto pass = beginPass(encoder, label);
        schedule.record(eye.shape, eye.texels.size(), [&](const auto& level, bool) {
            pass.SetPipeline(look.program);
            pass.SetBindGroup(0, eye.look);
            pass.DispatchWorkgroups(level.x, level.y);
        }, [&](const auto& level) {
            if (level.index == 1)
                pass.SetPipeline(reduce);
            const std::uint32_t at = 256 * (level.index - 1);
            pass.SetBindGroup(0, eye.cover, 1, &at);
            pass.DispatchWorkgroups(level.x, level.y);
        });
        pass.End();
    }
    [[nodiscard]] const wgpu::Buffer& texels(unsigned slot) const { return eyes.at(slot).texels; }

  private:
    struct Look {
        ComputeKind kind;
        wgpu::ComputePipeline program;
    };
    struct Eye {
        AskedBuffer texels, constants;
        gpu::pyramid::Pyramid shape;
        glm::uvec2 pixels{0};
        glm::mat4 before{1};
        bool covered = false; // The last frame looked at its depth.
        wgpu::BindGroup look, cover;
        wgpu::TextureView depth;
    };
    Device gpu;
    ComputePrograms programs;
    ComputePrograms additional; // Only the sample kernel first requested by a later raster switch.
    unsigned additionalSamples = 0;
    ComputeKind covers;
    wgpu::ComputePipeline reduce;
    std::array<Look, 2> first; // One sample, then four.
    AskedBuffer levels; // The number of each level, for all views.
    std::vector<Eye> eyes;
};

} // namespace engine::webgpu
