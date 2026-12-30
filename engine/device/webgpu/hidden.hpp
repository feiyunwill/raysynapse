#pragma once
// Quality::occlusionCulling on WebGPU: the passes that count what shows of each draw. What they test: ../hidden.hpp.
// Program: ../shaders/hidden.slang. Mirrors d3d12/hidden.hpp.

#include "asked.hpp"
#include "compute.hpp"
#include "scene-pass.hpp"
#include "../hidden.hpp"
#include "../hud.hpp"
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace engine::webgpu {

class HiddenPass {
  public:
    static constexpr unsigned SLOTS = 1 + unsigned(gpu::maxTargets); // Window, then each render target.
    // Why this device cannot, or null.
    static const char* fit(const wgpu::Limits& limits) {
        if (limits.maxStorageBuffersPerShaderStage < 4 || limits.maxComputeWorkgroupsPerDimension < gpu::hidden::COMMANDS ||
            limits.maxVertexBuffers < 4 || limits.maxVertexAttributes < 9)
            return "This device allows too few resources for a compute shader";
        return nullptr;
    }
    // With `later` the browser compiles in the background. Draw nothing before arrived().
    void create(const Device& device, const ComputePrograms::Load& load, bool later) {
        using namespace wgpu;
        gpu = device;
        programs.begin(device, later);
        const auto compute = ShaderStage::Compute;
        const auto written = [&](unsigned id) {
            return BindGroupLayoutEntry{.binding = id, .visibility = compute, .buffer = {.type = BufferBindingType::Storage}};
        };
        const auto frames = uniform(0, compute);
        tests = programs.kind({frames, storage(1, compute), storage(2, compute), written(4)});
        counts = programs.kind({frames, written(3), storage(4, compute)});
        writes = programs.kind({frames, storage(3, compute), storage(5, compute), written(6), written(7)});
        const char* const label = "Occlusion culling";
        programs.add(test, label, load("hidden-test"), tests, "hiddenTest");
        programs.add(start, label, load("hidden-starts"), counts, "hiddenStarts");
        programs.add(draws, label, load("hidden-draws"), writes, "hiddenDraws");
        results.create(device);
        eyes.resize(SLOTS);
    }
    [[nodiscard]] bool ready() const { return !eyes.empty(); }
    [[nodiscard]] bool arrived() { return programs.arrived(); }
    [[nodiscard]] std::uint64_t bytes() const {
        std::uint64_t sum = 0;
        for (const auto* buffer : {&boxes, &commands, &bits, &starts, &expected, &objects, &args})
            sum += buffer->size();
        return sum;
    }

    // Before begin(): whether there is memory for a view that tests so many objects, of a scene with so many Plan::words().
    // Asks for all of it in one frame, so that the answers come together.
    [[nodiscard]] Fit reserve(std::size_t tested, unsigned words) {
        if (denied)
            return Fit::no;
        const auto read = begun ? Fit::yes : results.reserve(), lists = read == Fit::no ? read : grow(tested, words), fit = std::max(read, lists);
        if (fit == Fit::no) {
            refusal = read == Fit::no ? Refused::readback : Refused::lists;
            if (!begun) { // Nothing uses the others.
                denied = true;
                results.release();
                for (auto* const buffer : all())
                    buffer->release(gpu);
            }
        }
        begun |= fit == Fit::yes;
        if (fit == Fit::yes) // In time, so that a view that finds a few more never waits for it.
            (void)grow(tested + tested / 3, words + words / 3);
        return fit;
    }
    [[nodiscard]] Refused refused() const { return refusal; } // After a no.
    // Something changed that may leave more memory.
    void retry() {
        for (auto* const buffer : all())
            buffer->retry();
        results.retry();
        denied = false;
    }

    // Take what came back since the last frame, also in a frame without a test.
    void collect() {
        for (const auto& reading : results.take()) {
            auto& from = eyes.at(reading.tag.slot);
            const auto end = reading.value.begin() + reading.tag.words;
            from.shown.assign(reading.value.begin(), end);
            std::copy_n(end, gpu::hidden::COUNTS, from.last.begin());
        }
    }
    // Upload the boxes of this frame and what the first round draws, after collect().
    template<class Work>
    void begin(const wgpu::Queue& queue, unsigned slot, gpu::hidden::Plan& plan, const glm::mat4& vp, glm::uvec2 pixels,
               bool reversed, const gpu::pyramid::Seen& seen, const wgpu::Buffer& pyramid, Work& work, auto& writer) {
        auto& eye = eyes.at(slot);
        const auto constants = work.prepare(writer, occlusionStorage<Work>(), plan, eye.shown, guess, vp,
                                            {glm::vec2(pixels), reversed ? 1.f : 0.f, 0}, seen.mips);
        now = {slot, plan.words()};
        if (!counting) {
            counting = programs.group(counts, {bind(0, frame), bind(3, starts), bind(4, bits)});
            writing = programs.group(writes, {bind(0, frame), bind(3, starts), bind(5, commands), bind(6, objects), bind(7, args)});
        }
        if (!eye.pyramid || eye.pyramid.Get() != pyramid.Get()) {
            eye.pyramid = pyramid;
            eye.test = programs.group(tests, {bind(0, frame), bind(1, boxes), bind(2, pyramid), bind(4, bits)});
        }
        queue.WriteBuffer(frame, 0, &constants, sizeof(constants));
        queue.WriteBuffer(boxes, 0, plan.boxes.data(), plan.boxes.size() * sizeof(gpu::hidden::Box));
        queue.WriteBuffer(bits, 0, guess.data(), 4 * guess.size());
    }
    // Between the two rounds, with the pyramid of what the first one drew.
    template<class Work> void look(const wgpu::CommandEncoder& encoder, Work& work) {
        const wgpu::ComputePassDescriptor label{.label = "Look for hidden objects"};
        auto pass = beginPass(encoder, label);
        work.record(occlusionStorage<Work>(), [&](unsigned x) {
            pass.SetPipeline(test);
            pass.SetBindGroup(0, eyes.at(now.slot).test);
            pass.DispatchWorkgroups(x);
        }, [&](unsigned x) {
            pass.SetPipeline(start);
            pass.SetBindGroup(0, counting);
            pass.DispatchWorkgroups(x);
        }, [&] {
            pass.SetPipeline(draws);
            pass.SetBindGroup(0, writing);
            pass.DispatchWorkgroupsIndirect(groups, 0);
        });
        pass.End();
        if (const auto room = results.room())
            encoder.CopyBufferToBuffer(bits, 4ull * gpu::hidden::SHOWS * now.words, room, 0, 4ull * (now.words + gpu::hidden::COUNTS));
    }
    // After the last draw of the frame, before its submission. The queue writes all of it ahead of that.
    template<class Work> void close(const wgpu::Queue& queue, const gpu::hidden::Plan& plan, Work& work) const {
        const auto all = work.close(occlusionStorage<Work>(), plan);
        queue.WriteBuffer(groups, 0, all.data(), sizeof(all));
        if (!plan.commands.empty())
            queue.WriteBuffer(commands, 0, plan.commands.data(), plan.commands.size() * sizeof(gpu::hidden::Command));
        if (!plan.list.empty())
            queue.WriteBuffer(expected, 0, plan.list.data(), 4 * plan.list.size());
    }
    void submitted() { results.submitted(now); }
    // For ScenePass::showing.
    [[nodiscard]] const wgpu::Buffer& listed() const { return expected; }
    [[nodiscard]] const wgpu::Buffer& counted() const { return objects; }
    [[nodiscard]] const wgpu::Buffer& arguments() const { return args; }
    // What the last finished frame of a view left out. See hidden::Count.
    using Counts = std::array<unsigned, gpu::hidden::COUNTS>;
    [[nodiscard]] const Counts& last(unsigned slot) const { return eyes.at(slot).last; }

  private:
    template<class Work> typename Work::Storage occlusionStorage() const {
        const auto id = [](const wgpu::Buffer& buffer) { return reinterpret_cast<uintptr_t>(buffer.Get()); };
        return {{id(bits), bits.size()}, {id(starts), starts.size()},
                {id(objects), objects.size()}, {id(args), args.size()}, {id(frame), frame.size()},
                {id(boxes), boxes.size()}, {id(groups), groups.size()}, {id(commands), commands.size()},
                {id(expected), expected.size()}};
    }
    struct Eye {
        wgpu::Buffer pyramid;
        wgpu::BindGroup test;
        Counts last{};
        std::vector<unsigned> shown; // A bit for each object that showed in that frame.
    };
    struct View {
        unsigned slot = 0, words = 0;
    };
    // The bits of what showed, then the counts. A frame fills as much as it has objects.
    using Results = std::array<unsigned, gpu::hidden::MOST / 32 + 1 + gpu::hidden::COUNTS>;
    [[nodiscard]] std::array<AskedBuffer*, 9> all() { return {&frame, &groups, &boxes, &commands, &bits, &starts, &expected, &objects, &args}; }
    // Bring in buffers for so much, with half as much again to spare.
    Fit grow(std::size_t tested, unsigned words) {
        namespace hidden = gpu::hidden;
        using wgpu::BufferUsage;
        const auto wish = [](AskedBuffer& at, std::uint64_t bytes, BufferUsage more) {
            return Wish{at, bytes, BufferUsage::Storage | more, (bytes + bytes / 2 + 3) & ~std::uint64_t(3)};
        };
        const hidden::Storage need(tested, words);
        const auto fit = fits(gpu, "Occlusion culling",
            {{frame, sizeof(hidden::Constants), BufferUsage::Uniform | BufferUsage::CopyDst},
             {groups, need.dispatch, BufferUsage::Indirect | BufferUsage::CopyDst},
             wish(boxes, need.boxes, BufferUsage::CopyDst), wish(commands, need.commands, BufferUsage::CopyDst),
             wish(bits, need.bits, BufferUsage::CopyDst | BufferUsage::CopySrc), wish(starts, need.prefixes, BufferUsage::None),
             wish(expected, need.objects, BufferUsage::CopyDst | BufferUsage::Vertex), wish(objects, need.objects, BufferUsage::Vertex),
             wish(args, need.arguments, BufferUsage::Indirect)});
        bool longer = false;
        if (fit == Fit::yes)
            for (auto* const buffer : all())
                longer |= buffer->take(gpu);
        if (longer) {
            for (auto& each : eyes)
                each.pyramid = nullptr;
            counting = nullptr;
        }
        return fit;
    }
    Device gpu;
    ComputePrograms programs;
    ComputeKind tests, counts, writes;
    wgpu::ComputePipeline test, start, draws;
    AskedBuffer frame, groups, boxes, commands, bits, starts, expected, objects, args;
    bool begun = false; // There is memory for the counts and for the first lists.
    bool denied = false; // Not even for the first ones, until retry().
    Refused refusal = Refused::lists;
    wgpu::BindGroup counting, writing;
    Readback<Results, View> results;
    std::vector<Eye> eyes;
    std::vector<unsigned> guess; // Plan::expect.
    View now;
};

} // namespace engine::webgpu
