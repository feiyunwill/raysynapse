// SPDX-License-Identifier: MIT
#include "../../passes/volume.hpp"

#include <cstdio>

namespace {
using namespace engine::gpu::passes::volume;
using namespace engine::gpu::detail;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

VolumeFrame scene(std::span<const VolumeStep> steps) {
    VolumeFrame frame;
    frame.layerScale = 2;
    const auto add = [&](unsigned slot, unsigned count, VolumeRect box) {
        auto& job = frame.jobs.emplace_back();
        job.slot = slot;
        job.cells = {16, 20, 32};
        job.voxels = true;
        job.steps = steps.first(count);
        job.visible = !box.empty();
        job.rect = box;
    };
    add(2, 1, {{2, 8}, {24, 48}});
    add(0, 4, {});
    add(1, 0, {{20, 40}, {70, 90}});
    auto& jobs = frame.jobs;
    jobs[0].view.sparks.x = 65;
    jobs[2].view.up.w = 1;
    jobs[2].view.sparks.x = 1024;
    jobs[2].view.follow.x = 1;
    jobs[2].view.own.x = 2;
    frame.follows = true;
    return frame;
}

void simulation(const VolumeFrame& frame) {
    Schedule schedule;
    schedule.prepare(frame, 3, 3);
    const auto work = schedule.simulation();
    std::size_t next = 0;
    const auto expect = [&](Pass pass, unsigned mask) -> const Batch& {
        check(next < work.size() && work[next].pass == pass && work[next].jobs == mask, "kernel order and selection");
        return work[next++];
    };
    expect(Pass::voxels, 3);
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned mask = i ? 2 : 3;
        const auto& carry = expect(Pass::advect, mask);
        check(carry.gas(1) == 1 - i % 2 && carry.groups(frame.jobs[1]) == glm::uvec3(4, 5, 8), "gas ping pong");
        check(expect(Pass::diverge, mask).target == 1, "initial pressure");
        for (unsigned j = 0; j < 9; ++j)
            check(expect(Pass::pressure, mask).target == j % 2, "pressure ping pong");
        expect(Pass::project, mask);
    }
    const auto& fly = expect(Pass::fly, 1);
    check(fly.constants(frame.jobs[0]) == 0 && fly.groups(frame.jobs[0]).x == 2, "spark constants");
    check(expect(Pass::measure, 3).groups(frame.jobs[1]) == glm::uvec3(2, 3, 4), "flame groups");
    expect(Pass::settle, 3);
    expect(Pass::follow, 4);
    check(next == work.size() && schedule.follows(), "follow while paused");
    check(latest(frame.jobs[0], 1) == 0 && latest(frame.jobs[1], 1) == 1 && latest(frame.jobs[2], 0) == 0, "odd, even and paused gas");
    unsigned visible = 0;
    schedule.lighting().each(frame, [&](unsigned, const VolumeJob& job) { visible = visible * 10 + job.slot; });
    check(visible == 21, "lighting uses visible slots in view order");
    schedule.prepare(frame, 3, 2);
    check(!schedule.follows(), "invalid lamp suppressed");
    schedule.prepare({}, 0);
    check(schedule.simulation().empty() && !schedule.lighting().jobs, "empty input clears all selections");
}

void composition(const VolumeFrame& frame) {
    Composition layers;
    layers.prepare(frame, 0, 2, false);
    check(layers.all.size() == 1 && layers.all.front().high == glm::ivec2(70, 90), "joint depth interval");
    check(!layers.haze && layers.sparks && layers.first == 0 && layers.speaker == 0, "smoke behind glass");
    layers.prepare(frame, 1, 3, true);
    check(layers.all.empty() && layers.haze && layers.first == 2 && layers.speaker == 2, "heat in front of glass");
    const auto copy = layers.behind(layers.here.at(0), {80, 100});
    check(copy.low == glm::ivec2(0, 14) && copy.high == glm::ivec2(80, 100), "heat margin clipped to scene");
    layers.prepare(frame, 1, 2, true);
    check(layers.here.empty() && !layers.haze && !layers.sparks, "offscreen run");
    try {
        layers.prepare(frame, 2, 4, false);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid run accepted");
}

void refusal(const VolumeFrame& original, std::span<const VolumeStep> steps) {
    Schedule schedule;
    const auto reject = [&](auto change) {
        auto frame = original;
        change(frame.jobs[0]);
        schedule.prepare(original, 3);
        try {
            schedule.prepare(frame, 3);
        } catch (const std::invalid_argument&) {
            check(schedule.simulation().empty() && !schedule.lighting().jobs, "stale dispatches after refusal");
            return;
        }
        throw std::runtime_error("malformed job accepted");
    };
    reject([](auto& job) { job.cells.y = 13; });
    reject([](auto& job) { job.slot = 3; });
    reject([](auto& job) { job.slot = 0; });
    reject([&](auto& job) { job.steps = steps; });
    reject([](auto& job) { job.view.sparks.x = 1025; });
    reject([](auto& job) { job.view.follow.x = 5; });
}
} // namespace

int main() {
    try {
        std::array<VolumeStep, 5> constants{};
        const auto frame = scene(constants);
        simulation(frame);
        composition(frame);
        refusal(frame, constants);
        std::puts("volume schedule: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
