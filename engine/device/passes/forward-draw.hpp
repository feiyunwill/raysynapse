// SPDX-License-Identifier: MIT
#pragma once
#include "forward.hpp"
#include "../cull.hpp"
#include "../rhi/graphics.hpp"
#include <optional>

namespace engine::gpu::passes::forward {

// Forward geometry and programs live as long as the device. Frame ranges
// and replaceable material tables are snapshots of a specific recording.
struct Memory {
    std::uint64_t object, bytes, offset = 0;
};
struct Mesh {
    std::span<const render::Draw> draws;
    bool runs;
    Memory vertices, indices;
    std::uint64_t layout;
};
struct Material {
    bool twoSided;
    std::uint64_t pipeline, table;
    // A confirmed compiler refusal skips only this program's surfaces.
    // An unprepared or missing program is still a broken binding.
    bool refused = false;
};
using Lease = rhi::Lease<10>; // Mesh, frame, instances, indirect, layout and four programs.

// All views sharing a command list cross the queue boundary together.
// A display-only list may contain no views. Validate every member before
// changing the first lease, then pin all imports until the actual signal.
class Submission {
    std::span<Lease> views;

  public:
    explicit Submission(std::span<Lease> batch) : views(batch) {
        for (auto& view : views)
            if (view.state() == rhi::QueueState::recorded && view.ticket().domain != views.front().ticket().domain)
                throw std::invalid_argument("Forward views belong to different queues");
        rhi::pinImports(*this);
    }
    void eachLease(auto visit) {
        for (auto& view : views)
            visit(view);
    }
    explicit Submission(Lease& view) : Submission(std::span(&view, 1)) {}
    Submission(const Submission&) = delete;
    Submission& operator=(const Submission&) = delete;

    rhi::Ticket accepted(std::uint64_t serial) noexcept {
        if (views.empty())
            return {};
        const rhi::Ticket signal{views.front().ticket().domain, serial};
        const bool valid = rhi::signalImports(*this, serial);
        views = {};
        return valid ? signal : rhi::Ticket{};
    }
};

// The native slot has already waited for this serial. Uncertain submissions
// must never be treated as completed or as unsubmitted recordings.
inline void retire(Lease& lease, std::uint64_t completed) {
    if (lease.state() != rhi::QueueState::idle && !lease.abandon() &&
        !lease.complete({lease.ticket().domain, completed}))
        throw std::logic_error("Forward resources are still in flight");
}

template<class Resolve>
class Batch {
  public:
    // The packet, material owner and culler lend immutable storage through
    // record(). Walk it before any uploads, without allocating a command list.
    Batch(View& selected, Mesh geometry, const cull::Plan* culled, Resolve resolve)
        : view(selected), mesh(geometry), plan(culled), material(resolve), owner(view.upload.domain) {
        view.checkSelection();
        if (view.phase != View::Phase::direct && view.phase != View::Phase::write)
            throw std::logic_error("Select forward work before preparing graphics");
        if (view.instances.size() != mesh.draws.size() || view.instances.size() > UINT32_MAX)
            throw std::invalid_argument("Invalid forward instance table");
        if (view.opaque.empty() && view.transparent.empty())
            return;
        const auto whole = [&](unsigned slot, Memory memory) {
            return rhi::BufferBinding{adopt<rhi::Buffer>(slot, memory.object), {0, memory.bytes}, memory.bytes};
        };
        graphics.emplace(owner, rhi::Mesh{whole(1, mesh.vertices), whole(2, mesh.indices),
                                           sizeof(render::Vertex), sizeof(std::uint32_t)},
                         unsigned(view.instances.size()));
        if (view.indirect()) {
            if (!plan || plan->commands.size() != view.written.size / view.storage->stride)
                throw std::invalid_argument("Unmatched culling plan");
            stream = {{{view.buffer, view.storage->object}, view.written, view.storage->bytes},
                      view.version, view.storage->stride, unsigned(plan->commands.size())};
            checkPlan();
        }
        const auto check = [&](const rhi::GraphicsBinding& state) {
            auto& current = programs[state.pipeline.handle.id.slot];
            if (current.object && current != state.pipeline)
                throw std::invalid_argument("Unstable forward program");
            current = state.pipeline;
        };
        const auto ignore = [](const auto&) {};
        walk(view.opaque, false, view.indirect(), check, ignore, ignore);
        walk(view.transparent, true, false, check, ignore, ignore);
    }

    // Some native uploads share one allocation. The object and physical
    // subrange come from the slot that will actually supply this view.
    void bind(Lease& flight, Memory frame, Memory instances) {
        view.checkSelection();
        const auto fits = [](Memory m, std::uint64_t size) {
            return m.object && m.offset <= m.bytes && size <= m.bytes - m.offset;
        };
        const auto aliasesMesh = [&](Memory upload) {
            return upload.object == mesh.vertices.object || upload.object == mesh.indices.object;
        };
        if (lease || !fits(frame, sizeof(Uniforms)) || !fits(instances, view.instances.size_bytes()) ||
            aliasesMesh(frame) || aliasesMesh(instances) ||
            (frame.object == instances.object && instances.offset < frame.offset + sizeof(Uniforms) &&
             frame.offset < instances.offset + view.instances.size_bytes()) ||
            (stream.count && (frame.object == stream.arguments.buffer.object ||
                              instances.object == stream.arguments.buffer.object)))
            throw std::invalid_argument("Invalid forward frame or instance upload");
        flight.begin(owner);
        try {
            constants = {{view.upload}, frame.object};
            flight.retain(constants);
            if (frame.object != instances.object)
                flight.retain(adopt<rhi::Buffer>(4, instances.object, view.upload.generation));
            if (graphics) {
                graphics->retain(flight);
                flight.retain(adopt<rhi::BindingLayout>(0, mesh.layout));
                for (const auto& program : programs)
                    if (program.object)
                        flight.retain(program);
                if (stream.count)
                    flight.retain(stream.arguments.buffer);
            }
            flight.seal();
            lease = &flight;
        } catch (...) {
            (void)flight.abandon();
            throw;
        }
    }

    template<class Snapshot, class Bind, class Draw, class Run>
    void record(Snapshot snapshot, Bind bind, Draw draw, Run run) {
        if (!lease || lease->state() != rhi::QueueState::recorded)
            throw std::logic_error("Unbound forward draw");
        // The same native slot can be abandoned and reused by a retry.
        lease->require(constants);
        view.draw(snapshot, [&](auto ids, bool blended, bool indirect) {
            walk(ids, blended, indirect, [&](const rhi::GraphicsBinding& state) {
                if (state.pipeline != programs[state.pipeline.handle.id.slot])
                    throw std::logic_error("Forward pipeline changed before recording");
                bind(state);
            }, draw, run);
        });
    }

  private:
    // Replay the producer's grouping against the selected IDs and uploaded
    // mesh once, before staging. Recording then visits only material runs.
    void checkPlan() const {
        std::size_t group = 0;
        unsigned next = 0, end = 0;
        render::encodeInstances(mesh.draws, view.opaque, mesh.runs,
            [&](unsigned, unsigned slot) {
                if (next != end || group == plan->runs.size())
                    throw std::invalid_argument("Incomplete culling runs");
                const auto& run = plan->runs[group++];
                if (run.material != slot || run.first != next || run.count > stream.count - next)
                    throw std::invalid_argument("Invalid culling material run");
                end = next + run.count;
            },
            [&](unsigned id, unsigned first, unsigned count, unsigned copies) {
                if (next == end)
                    throw std::invalid_argument("Missing culling command");
                const auto& item = plan->commands[next++];
                if (item.id != id || item.count != copies || item.firstIndex != first || item.indexCount != count)
                    throw std::invalid_argument("Indirect command does not match the selected instance run");
                (void)graphics->indexed({first, count, id, copies});
            });
        if (next != stream.count || group != plan->runs.size())
            throw std::invalid_argument("Unexpected culling commands or runs");
    }

    template<class Ref>
    rhi::Import<Ref> adopt(unsigned slot, std::uint64_t object, unsigned generation = 1) const {
        return {Ref{{owner, slot, generation}}, object};
    }

    template<class Bind, class Draw, class Run>
    void walk(std::span<const unsigned> ids, bool blended, bool indirect, Bind bind, Draw draw, Run run) {
        if (ids.empty())
            return;
        bool skip = false;
        const auto select = [&](unsigned, unsigned slot) {
            const auto native = material(blended, slot);
            const auto index = unsigned(blended) * 2 + unsigned(native.twoSided);
            skip = native.refused;
            if (skip) {
                if (native.pipeline || !native.table || programs[index].object || (lease && !refused[index]))
                    throw std::invalid_argument("Invalid forward program refusal");
                refused[index] = true;
                return;
            }
            if (refused[index])
                throw std::logic_error("Forward program changed after refusal");
            // The native material owner retains the whole descriptor table
            // through its fence. The flight only needs one entry per program.
            const rhi::GraphicsBinding state{adopt<rhi::Graphics>(index, native.pipeline),
                                             adopt<rhi::BindingLayout>(0, mesh.layout),
                                             adopt<rhi::BindingSet>(slot, native.table, view.upload.generation)};
            graphics->validate(state);
            bind(state);
        };
        if (!indirect) {
            render::encodeInstances(mesh.draws, ids, mesh.runs, select,
                [&](unsigned id, unsigned first, unsigned count, unsigned copies) {
                    const auto call = graphics->indexed({first, count, id, copies});
                    if (!skip)
                        draw(call);
                });
            return;
        }
        for (const auto& group : plan->runs) {
            const auto command = graphics->indirect(stream, view.version, group.first, group.count);
            select(0, group.material);
            if (!skip)
                run(command);
        }
    }

    View& view;
    Mesh mesh;
    const cull::Plan* plan;
    Resolve material;
    rhi::Domain owner;
    std::optional<rhi::GraphicsEncoder> graphics;
    rhi::Indirect stream{};
    std::array<rhi::Import<rhi::Graphics>, 4> programs{};
    std::array<bool, 4> refused{};
    rhi::Import<rhi::Buffer> constants;
    Lease* lease = nullptr;
};
} // namespace engine::gpu::passes::forward
