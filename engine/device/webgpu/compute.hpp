#pragma once
// What the compute passes of a frame share: layouts with one group, programs that can compile in the background
// and small results that come back a few frames later.

#include "asked.hpp"
#include "own.hpp"
#include <webgpu/webgpu_cpp.h>

#include <array>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace engine::webgpu {

struct ComputeKind {
    wgpu::BindGroupLayout layout;
    wgpu::PipelineLayout pipeline;
};

class ComputePrograms {
  public:
    using Load = std::function<wgpu::ShaderModule(const char*)>;
    // With `later` the browser compiles in the background. Use no program before arrived().
    void begin(const Device& device, bool later) {
        gpu = device;
        coming = later ? std::make_shared<Coming>() : nullptr;
        places.clear();
        draws.clear();
    }
    [[nodiscard]] ComputeKind kind(std::initializer_list<wgpu::BindGroupLayoutEntry> entries) const {
        ComputeKind made;
        const wgpu::BindGroupLayoutDescriptor shape{.entryCount = entries.size(), .entries = entries.begin()};
        made.layout = gpu.CreateBindGroupLayout(&shape);
        const wgpu::PipelineLayoutDescriptor desc{.bindGroupLayoutCount = 1, .bindGroupLayouts = &made.layout};
        made.pipeline = gpu.CreatePipelineLayout(&desc);
        return made;
    }
    [[nodiscard]] wgpu::BindGroup group(const ComputeKind& of, std::initializer_list<wgpu::BindGroupEntry> entries) const {
        const wgpu::BindGroupDescriptor desc{.layout = of.layout, .entryCount = entries.size(), .entries = entries.begin()};
        return gpu.CreateBindGroup(&desc);
    }
    // `to` must stay where it is until arrived().
    void add(wgpu::ComputePipeline& to, const char* label, const wgpu::ShaderModule& code, const ComputeKind& of, const char* entry) {
        const wgpu::ComputePipelineDescriptor desc{.label = label, .layout = of.pipeline, .compute = {.module = code, .entryPoint = entry}};
        if (!coming) {
            to = gpu.CreateComputePipeline(&desc);
            return;
        }
        places.push_back(&to);
        coming->programs.emplace_back();
        gpu.CreateComputePipelineAsync(&desc, wgpu::CallbackMode::AllowSpontaneous,
                                       [coming = coming, at = places.size() - 1, name = std::string(label)](wgpu::CreatePipelineAsyncStatus, wgpu::ComputePipeline made,
                                                                                                            wgpu::StringView why) {
                                           coming->programs[at] = std::move(made);
                                           if (!coming->programs[at] && coming->fault.empty())
                                               coming->fault = name + ": " + std::string(std::string_view(why));
                                       });
    }
    // The same for a program that draws.
    void add(wgpu::RenderPipeline& to, const wgpu::RenderPipelineDescriptor& desc) {
        if (!coming) {
            to = gpu.CreateRenderPipeline(&desc);
            return;
        }
        draws.push_back(&to);
        coming->draws.emplace_back();
        gpu.CreateRenderPipelineAsync(&desc, wgpu::CallbackMode::AllowSpontaneous,
                                      [coming = coming, at = draws.size() - 1, name = std::string(std::string_view(desc.label))](
                                          wgpu::CreatePipelineAsyncStatus, wgpu::RenderPipeline made, wgpu::StringView why) {
                                          coming->draws[at] = std::move(made);
                                          if (!coming->draws[at] && coming->fault.empty())
                                              coming->fault = name + ": " + std::string(std::string_view(why));
                                      });
    }
    // Why one of them will never come. Empty while there is hope.
    [[nodiscard]] std::string fault() const { return coming ? coming->fault : std::string(); }
    [[nodiscard]] bool arrived() {
        if (!coming)
            return true;
        for (const auto& program : coming->programs)
            if (!program)
                return false;
        for (const auto& draw : coming->draws)
            if (!draw)
                return false;
        for (std::size_t i = 0; i < places.size(); ++i)
            *places[i] = std::move(coming->programs[i]);
        for (std::size_t i = 0; i < draws.size(); ++i)
            *draws[i] = std::move(coming->draws[i]);
        coming = nullptr;
        return true;
    }

  private:
    // Programs that the browser still compiles, and where they go. It outlives this while one is on its way.
    struct Coming {
        std::vector<wgpu::ComputePipeline> programs;
        std::vector<wgpu::RenderPipeline> draws;
        std::string fault;
    };
    Device gpu;
    std::shared_ptr<Coming> coming;
    std::vector<wgpu::ComputePipeline*> places;
    std::vector<wgpu::RenderPipeline*> draws;
};

// Copy a T to room() in the encoder of a frame and call submitted() after its submission. Tag says what it was.
// `more` bytes of numbers may follow the T. Ask for the same in every call of a frame.
template <class T, class Tag>
class Readback {
  public:
    struct Reading {
        Tag tag;
        T value;
        std::vector<unsigned> more;
    };
    void create(const Device& device) {
        gpu = device;
        inbox = std::make_shared<Inbox>();
        inbox->idle = {5, 4, 3, 2, 1, 0};
    }
    // Before the first frame: whether there is memory for what the frames on their way read.
    [[nodiscard]] Fit reserve(std::uint64_t more = 0) {
        auto all = Fit::yes;
        for (unsigned i = 0; i < buffers.size(); ++i)
            if (const auto one = ready(i, more); one != Fit::yes && all != Fit::no)
                all = one;
        return all;
    }
    // Gives back what reserve() took, before the first frame has used it.
    void release() {
        for (auto& buffer : buffers)
            buffer.release(gpu);
    }
    void retry() {
        for (auto& buffer : buffers)
            buffer.retry();
        refused = false;
    }
    // Whether the browser said no to a longer one, so that frames go without.
    [[nodiscard]] bool isShort() const { return refused; }
    // What came back since the last call, oldest first.
    [[nodiscard]] std::vector<Reading> take() { return std::exchange(inbox->readings, {}); }
    // The buffer of this frame. When the page is behind or the browser has none yet, the frame goes without.
    [[nodiscard]] wgpu::Buffer room(std::uint64_t more = 0) {
        auto& idle = inbox->idle;
        for (auto i = idle.size(); pending == NONE && i--;) {
            const auto fit = ready(idle[i], more);
            refused |= fit == Fit::no;
            if (fit == Fit::yes) {
                pending = idle[i];
                idle.erase(idle.begin() + std::ptrdiff_t(i));
            }
        }
        return pending == NONE ? wgpu::Buffer() : wgpu::Buffer(buffers[pending]);
    }
    void submitted(const Tag& tag, std::uint64_t more = 0) {
        if (pending == NONE)
            return;
        const auto at = std::exchange(pending, NONE);
        const wgpu::Buffer& buffer = buffers[at];
        buffer.MapAsync(wgpu::MapMode::Read, 0, sizeof(T) + more, wgpu::CallbackMode::AllowSpontaneous,
                        [box = inbox, buffer, tag, more, at](wgpu::MapAsyncStatus status, wgpu::StringView) {
                            if (status == wgpu::MapAsyncStatus::Success) {
                                Reading reading{tag, {}, {}};
                                const auto* from = static_cast<const std::byte*>(buffer.GetConstMappedRange(0, sizeof(T) + more));
                                std::memcpy(&reading.value, from, sizeof(T));
                                reading.more.resize(more / 4);
                                if (more)
                                    std::memcpy(reading.more.data(), from + sizeof(T), more);
                                box->readings.push_back(std::move(reading));
                            }
                            if (buffer.GetMapState() == wgpu::BufferMapState::Mapped)
                                buffer.Unmap();
                            box->idle.push_back(at);
                        });
    }

  private:
    static constexpr unsigned NONE = ~0u;
    struct Inbox { // Outlives this while a map is on its way.
        std::vector<Reading> readings;
        std::vector<unsigned> idle; // Which of the buffers no frame reads.
    };
    Fit ready(unsigned i, std::uint64_t more) {
        const auto fit = buffers[i].fits(gpu, "Readback", sizeof(T) + more, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        if (fit == Fit::yes)
            buffers[i].take(gpu);
        return fit;
    }
    Device gpu;
    std::shared_ptr<Inbox> inbox;
    std::array<AskedBuffer, 6> buffers;
    unsigned pending = NONE;
    bool refused = false;
};

} // namespace engine::webgpu
