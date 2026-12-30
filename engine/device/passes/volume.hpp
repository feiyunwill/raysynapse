// SPDX-License-Identifier: MIT
#pragma once
#include "../volume.hpp"
#include <bit>

namespace engine::gpu::passes::volume {

inline constexpr unsigned turns = 4;
inline constexpr unsigned sweeps = 9; // Pressure starts at one and must finish at zero.
static_assert(sweeps % 2 == 1 && maxVolumes <= 32);

enum class Pass { voxels, advect, diverge, pressure, project, fly, measure, settle, follow };

// The mask addresses distance-sorted jobs in this view. The slot on the job
// addresses persistent gas and its two images, independently of sort order.
struct Selection {
    std::uint32_t jobs = 0;

    template <class Record>
    void each(const detail::VolumeFrame& frame, Record record) const {
        for (auto mask = jobs; mask; mask &= mask - 1) {
            const auto j = unsigned(std::countr_zero(mask));
            record(j, frame.jobs[j]);
        }
    }

    // Flame reduction and half-resolution illumination share this footprint.
    static glm::uvec3 groups(const detail::VolumeJob& job) { return (job.cells + 7u) / 8u; }
};

struct Batch : Selection {
    Pass pass;
    unsigned turn, target;

    constexpr Batch(Pass kernel = Pass::voxels, std::uint32_t mask = 0, unsigned step = 0, unsigned output = 0)
        : Selection{mask}, pass(kernel), turn(step), target(output) {}

    [[nodiscard]] glm::uvec3 groups(const detail::VolumeJob& job) const {
        switch (pass) {
        case Pass::fly:
            return {(unsigned(job.view.sparks.x) + 63) / 64, 1, 1};
        case Pass::measure:
            return Selection::groups(job);
        case Pass::settle:
        case Pass::follow:
            return {1, 1, 1};
        default:
            return job.cells / 4u;
        }
    }
    [[nodiscard]] unsigned constants(const detail::VolumeJob& job) const {
        return pass == Pass::fly ? unsigned(job.steps.size()) - 1 : turn;
    }
    [[nodiscard]] unsigned gas(unsigned initial) const { return initial ^ (turn & 1u); }
};

inline unsigned latest(const detail::VolumeJob& job, unsigned initial) {
    return initial ^ (unsigned(job.steps.size()) & 1u);
}

// One command list. The persistent slots and the plan outlive recording.
// Abandoning a list drops these references without consuming any steps.
class Pending {
  public:
    Pending() = default;
    Pending(const Pending&) = delete;
    Pending& operator=(const Pending&) = delete;

    template <class Index>
    void encoded(detail::VolumePlan& input, const detail::VolumeFrame& frame, Index index) {
        plan = &input;
        count = 0;
        for (const auto& job : frame.jobs)
            if (job.steps.size() % 2)
                flips.at(count++) = &index(job.slot);
    }

    void submitted() noexcept {
        if (!plan)
            return;
        for (unsigned i = 0; i < count; ++i)
            *flips[i] ^= 1;
        plan->recorded();
        plan = nullptr;
    }

  private:
    detail::VolumePlan* plan = nullptr;
    std::array<unsigned*, maxVolumes> flips;
    unsigned count = 0;
};

// A batch writes disjoint regions. Finish all its regions before the next
// batch, except for lamp updates which may share a destination. The backend
// owns synchronization and publishes the new gas index on its own timeline.
class Schedule {
  public:
    void prepare(const detail::VolumeFrame& frame, std::size_t capacity, std::size_t lamps) {
        count = 0;
        light = {};
        if (frame.jobs.size() > maxVolumes || !frame.layerScale)
            throw std::invalid_argument("Invalid smoke layer or job count");
        std::uint32_t slots = 0, solids = 0, sparks = 0, follow = 0, visible = 0;
        std::array<std::uint32_t, turns> active{};
        for (unsigned j = 0; j < frame.jobs.size(); ++j) {
            const auto& job = frame.jobs[j];
            if (job.slot >= capacity || job.slot >= maxVolumes || (slots & (1u << job.slot)) || job.steps.size() > turns)
                throw std::invalid_argument("Invalid volume slot or step count");
            slots |= 1u << job.slot;
            for (int axis = 0; axis < 3; ++axis)
                if (job.cells[axis] < 8 || job.cells[axis] > detail::volumeAxis || job.cells[axis] % 4)
                    throw std::invalid_argument("Invalid volume grid");
            const auto valid = [](float n, unsigned limit) {
                return n >= 0 && n <= float(limit) && float(unsigned(n)) == n;
            };
            if (!valid(job.view.sparks.x, maxVolumeSparks) || !valid(job.view.follow.x, maxVolumeLamps))
                throw std::invalid_argument("Invalid spark or lamp count");
            const auto bit = 1u << j;
            for (unsigned i = 0; i < job.steps.size(); ++i)
                active[i] |= bit;
            if (job.voxels)
                solids |= bit;
            if (job.view.sparks.x > 0)
                sparks |= bit;
            if (job.visible)
                visible |= bit;
            if (job.view.follow.x > 0) {
                // Vulkan may be given fewer lamps than the original plan.
                bool bound = true;
                for (unsigned i = 0; i < unsigned(job.view.follow.x); ++i)
                    bound &= job.view.own[int(i)] < lamps;
                if (bound)
                    follow |= bit;
            }
        }
        const auto add = [&](Batch batch) {
            if (batch.jobs)
                batches[count++] = batch;
        };
        add({Pass::voxels, active[0] & solids});
        for (unsigned i = 0; i < turns && active[i]; ++i) {
            add({Pass::advect, active[i], i});
            add({Pass::diverge, active[i], i, 1});
            for (unsigned sweep = 0; sweep < sweeps; ++sweep)
                add({Pass::pressure, active[i], i, sweep % 2});
            add({Pass::project, active[i], i});
        }
        add({Pass::fly, active[0] & sparks});
        add({Pass::measure, active[0]});
        add({Pass::settle, active[0]});
        add({Pass::follow, follow});
        light.jobs = visible;
    }

    [[nodiscard]] std::span<const Batch> simulation() const { return std::span(batches).first(count); }
    [[nodiscard]] const Selection& lighting() const { return light; }
    [[nodiscard]] bool follows() const { return count && batches[count - 1].pass == Pass::follow; }

  private:
    std::array<Batch, 1 + turns * (sweeps + 3) + 4> batches{};
    unsigned count = 0;
    Selection light;
};

// Every transparent run uses the same scene depth. Only its visible smoke
// contributes to the current layer. Heat distortion needs a local scene copy.
struct Composition {
    std::vector<detail::VolumeRect> all, here;
    std::size_t first = 0, speaker = 0;
    bool haze = false, sparks = false;

    void prepare(const detail::VolumeFrame& frame, std::size_t begin, std::size_t end, bool layered) {
        all.clear();
        here.clear();
        first = speaker = end;
        haze = sparks = false;
        if (begin > end || end > frame.jobs.size())
            throw std::invalid_argument("Invalid smoke layer interval");
        for (std::size_t j = 0; j < frame.jobs.size(); ++j) {
            const auto& job = frame.jobs[j];
            if (!job.visible)
                continue;
            // The first group can skip a farther plume in a disjoint
            // screen region. It too must have depth when the scene resumes.
            if (!layered)
                all.push_back(job.rect);
            if (j < begin || j >= end)
                continue;
            if (first == end)
                first = j;
            if (!haze || job.bends())
                speaker = j;
            haze |= job.bends();
            sparks |= job.view.sparks.x > 0;
            here.push_back(job.rect);
        }
        detail::joinRects(all);
        detail::joinRects(here);
    }

    static detail::VolumeRect behind(const detail::VolumeRect& rect, glm::ivec2 bounds) {
        return {glm::max(rect.low - 26, glm::ivec2(0)), glm::min(rect.high + 26, bounds)};
    }
};
} // namespace engine::gpu::passes::volume
