// SPDX-License-Identifier: MIT
#include "../../passes/volume.hpp"
#include "../../../render/lights.hpp"
#include <glm/gtc/matrix_transform.hpp>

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
    schedule.prepare(frame, 3, 0);
    check(!schedule.follows(), "removed light list");
    schedule.prepare(frame, 3, 3);
    check(schedule.follows(), "restored light list");
    schedule.prepare({}, 0, 0);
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
    layers.prepare(frame, 2, 3, false);
    check(layers.all.size() == 1 && layers.all.front().low == frame.jobs[0].rect.low,
          "The shared depth layer missed a farther plume reserved for the late pass");
    layers.prepare(frame, 1, 2, true);
    check(layers.here.empty() && !layers.haze && !layers.sparks, "offscreen run");
    try {
        layers.prepare(frame, 2, 4, false);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid run accepted");
}

// A late canvas timeout submits simulation, but returns false for the picture.
// Retry the same list with no setVolumes between the attempts.
void retry() {
    VolumePlan plan;
    plan.reserve(1, 1u << 19, false);
    std::array<engine::gpu::Volume, 1> list{};
    list[0].steady = true;
    VolumePlan::Scene view;
    view.eye = {0, 1, 3};
    view.size = {1280, 720};
    view.vp = glm::perspective(.7f, 16.f / 9, .1f, 100.f) * glm::lookAt(view.eye, glm::vec3(0, .8f, 0), glm::vec3(0, 1, 0));
    Schedule schedule;
    unsigned gas = 0;
    enum class Result { shown, earlyWait, timeout, abandoned };
    const auto draw = [&](Result result, unsigned expected, bool reset = false) {
        Pending pending;
        if (result == Result::earlyWait) {
            pending.submitted();
            return false;
        }
        VolumeFrame frame;
        plan.frame(frame, view, std::span<const engine::render::lights::Light>{});
        schedule.prepare(frame, 1, 3);
        const auto& job = frame.jobs.at(0);
        check(job.visible && job.steps.size() == expected, "warm frame or retry has unexpected steps");
        if (expected)
            check((job.steps.front().control.w != 0) == reset, "unexpected volume restart");
        pending.encoded(plan, frame, [&](unsigned slot) -> unsigned& {
            check(!slot, "wrong gas slot");
            return gas;
        });
        if (result == Result::abandoned)
            return false;
        pending.submitted();
        pending.submitted(); // The display list can follow an accepted scene.
        return result == Result::shown;
    };
    plan.set(list, 0, 0);
    check(draw(Result::shown, 1, true) && gas == 1, "cold gas");
    plan.set(list, 1. / 60, 0);
    check(!draw(Result::earlyWait, 0) && gas == 1, "wait before simulation");
    check(!draw(Result::timeout, 1) && gas == 0, "accepted prefix advances once");
    check(draw(Result::shown, 0) && gas == 0, "retry reuses the accepted prefix");
    plan.set(list, 1. / 60, 0);
    check(!draw(Result::abandoned, 1) && gas == 0, "throw before submission");
    check(draw(Result::shown, 1) && gas == 1, "retry abandoned steps");
    plan.set(list, 2. / 60, 0);
    check(!draw(Result::timeout, 2) && gas == 1 && draw(Result::shown, 0), "even steps");
    plan.shrink("allocation refused");
    check(draw(Result::shown, 1, true), "reduced same-list restart");
    plan.set(list, 1. / 60, 0);
    check(draw(Result::shown, 1), "next tick resumes");
}

void refusal(const VolumeFrame& original, std::span<const VolumeStep> steps) {
    Schedule schedule;
    const auto reject = [&](auto change) {
        auto frame = original;
        change(frame.jobs[0]);
        schedule.prepare(original, 3, 3);
        try {
            schedule.prepare(frame, 3, 3);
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
        retry();
        composition(frame);
        refusal(frame, constants);
        std::puts("volume schedule: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
