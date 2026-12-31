// SPDX-License-Identifier: MIT
#pragma once

#include "../../render/bend.hpp"
#include "../../render/skinning.hpp"
#include "../rhi/types.hpp"

namespace engine::gpu::passes::deform {

// Targets in a window frame share the first pose. A window cut poses again,
// but a cut on an adjacent target must keep the window's motion.
struct View {
    bool share, reset;
    View(bool recorded, bool target, bool cut, bool beside)
        : share(recorded && (target || !cut)), reset(cut && !(target && beside)) {}
    // A view which borrows the result must not commit an older, abandoned
    // plan. A newly planned but invisible cast still advances its history.
    [[nodiscard]] bool owns(std::size_t count) const { return count && !share; }
};

// The pose which the views of one window frame share. Queue acceptance makes
// it available. A window attempt that reaches the adapter ends the sharing
// whatever becomes of it. A held or refused window starts another frame.
class Frame {
    std::uint64_t current = 0, tail = 0;
    bool posed = false, beside = false;

  public:
    // Call before anything reads the scene. A pass of the host may publish more
    // vertices while the view records. Those stay queued for the next view.
    template<class Tail>
    [[nodiscard]] View begin(std::uint64_t frame, bool target, bool cut, const Tail& source) noexcept {
        tail = source.recorded().value;
        posed = posed && current == frame;
        current = frame;
        const View view(posed, target, cut, beside);
        posed = posed && target;
        return view;
    }
    void accepted(bool target) noexcept {
        posed = target;
        beside = beside || !target;
    }
    // The window showed its targets without a view of its own.
    void presented() noexcept { posed = beside = false; }
    [[nodiscard]] std::uint64_t staged() const noexcept { return tail; }
};

// Only a submitted picture consumes staged tail rows. The pose owner
// additionally publishes palette history, even if it had no visible runs.
template<class Tail, class PoseOwner>
void submitted(Frame& frame, bool target, Tail& tail, PoseOwner* owner) {
    tail.committed({frame.staged()});
    if (owner)
        owner->committed();
    frame.accepted(target);
}

inline constexpr std::uint64_t vertex = sizeof(render::Vertex);

struct Bend {
    unsigned groups;
    rhi::CopyRegion copy;
    Bend(const render::BendProfile& job, std::size_t source, std::size_t scratch,
         std::uint64_t offset, std::uint64_t destination)
        : groups(job.groups(source, scratch)), copy{job.outputBase * vertex, offset, job.count * vertex} {
        if (offset % vertex || !copy.fits(scratch * vertex, destination))
            throw std::invalid_argument("Invalid bend target");
    }
};

// Browser bindings contain one expanded row per vertex. A native device can
// instead rebase a repeated actor to its first owner's stored rows.
enum class Rows { expanded, stored };
struct Storage {
    std::uint64_t rest, weights, palette, output;
};
struct Dispatch {
    render::SkinProfile profile;
    unsigned rest, weights, shift, groups;
};

// Borrow the history until its next plan(). The queue owner alone decides
// when to commit. A retry without acceptance reads committed palette rows.
class Pose {
    const render::Skinning& setup;
    render::SkinProfile job;
    std::uint64_t offset;

  public:
    render::SkinHistory::Plan plan;
    Pose(const render::Skinning& source, render::SkinHistory& history, render::SkinProfile profile,
         const render::SkinNeed& need, bool reset, bool target, bool retained, bool holds,
         std::uint64_t start, std::uint64_t capacity)
        : setup(source), job(profile), offset(start) {
        if (offset % vertex || !rhi::ByteRange{offset, job.count * vertex}.fits(capacity))
            throw std::invalid_argument("Invalid skinning target");
        plan = history.plan(setup, job, reset && !(retained && target), retained && holds, &need, holds);
    }

    [[nodiscard]] bool rebase() const { return !setup.editable() && setup.weightRows() < job.count; }

    void check(Rows rows, Storage room) const {
        const auto count = setup.vertices();
        const auto rest = rows == Rows::stored ? setup.restRows() : count;
        const auto weights = rows == Rows::stored ? setup.weightRows() : count;
        if (room.rest < rest * vertex || room.weights < weights * setup.weightStride() ||
            room.palette < 2ull * plan.current.size_bytes() || room.output < count * vertex)
            throw std::length_error("Skinning buffers are shorter than the active pose");
    }

    template<class Emit>
    void each(Rows rows, Emit emit) const {
        const bool sharedRest = rows == Rows::stored && setup.restRows() < job.count;
        const bool sharedWeights = rows == Rows::stored && rebase();
        for (std::size_t i = 0; i < plan.runs.size(); ++i) {
            const auto part = [&](render::SkinRun slice, unsigned stored, unsigned shift) {
                const auto motion = job.motion | (i < plan.kept ? 2u : 0u);
                emit(Dispatch{{slice.count, job.joints, motion, slice.first},
                              sharedRest ? stored : slice.first, stored, shift, (slice.count + 127u) / 128u});
            };
            const auto run = plan.runs[i];
            if (sharedWeights)
                render::detail::visitSkinBlocks(setup, run, part);
            else
                part(run, run.first, 0);
        }
    }

    // Keep copies whole when a dispatch splits at an actor's palette boundary.
    template<class Emit>
    void copies(Emit emit) const {
        for (auto run : plan.runs)
            emit(rhi::CopyRegion{run.first * vertex, offset + run.first * vertex, run.count * vertex});
    }
};

} // namespace engine::gpu::passes::deform
