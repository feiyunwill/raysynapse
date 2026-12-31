// SPDX-License-Identifier: MIT
#include "../../passes/sky.hpp"

#include <cstdio>

namespace {
using namespace engine::gpu::passes::sky;
using namespace engine::gpu::detail;

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

void abandonedViews() {
    Recovery<2> recovery;
    SkyWork work;
    unsigned newest = 1;
    bool blank = false;
    recovery.abandon();
    SkyWork::Inputs monitor{}, window{}, next{};
    recovery.prepare(1, work, monitor, newest, blank);
    check(monitor.cut && blank && !newest && recovery.arrives(0), "window cut lost on monitor retry");
    newest = 1;
    blank = false;
    recovery.prepare(0, work, window, newest, blank);
    recovery.prepare(1, work, next, newest, blank);
    check(window.cut && !next.cut && newest && !blank, "second view must reset history exactly once");
}

void sequence() {
    engine::render::OpenSky sky;
    sky.tier = engine::render::SkyTier::medium;
    engine::render::Perspective camera{.eye = {0, 2, 0}, .forward = {0, 0, -1}, .fovY = 1,
                                       .aspect = 16.f / 9, .nearClip = .1f, .farClip = 500};
    SkyWork work;
    work.track = SkyTrack(2);
    work.clouds = CloudWork(2);
    Schedule schedule;
    unsigned current = 0;
    bool blank = true;
    unsigned requests = 0;
    const auto step = [&](unsigned slot, bool ready, bool cut = false) {
        sky.time += 1 / 60.;
        schedule.plan(work, slot, sky, camera, {.size = {1920, 1080}, .cut = cut || work.clouds.arrives(slot)},
                      current, blank, [&] {
                          ++requests;
                          return ready;
                      });
        current = schedule.newest();
        blank = false;
    };
    step(0, false, true);
    const auto air = schedule.atmosphere();
    check(air.size() >= 5 && air.front().pass == Air::through && air.back().pass == Air::view && current == 1, "cold atmosphere");
    for (unsigned i = 0; i < 3; ++i) {
        const auto& turn = air[i + 1];
        check(turn.pass == Air::scatter && turn.groups == skyAgainGroups && turn.source == i % 2 && turn.target == 1 - i % 2,
              "three alternating scattering turns");
    }
    const auto light = schedule.lighting();
    std::size_t next = 0;
    for (unsigned i = 0; i < 3; ++i) {
        const auto& table = light[next++];
        check(table.pass == Light::table && table.output == i && table.first == (i == 0) && table.last == (i == 2), "atlas initialization");
    }
    check(light[next++].pass == Light::whole, "whole cube");
    for (unsigned level = 1; level < skyCubeLevels; ++level) {
        const auto& smaller = light[next++];
        check(smaller.pass == Light::smaller && smaller.input == level - 1 && smaller.output == level &&
              smaller.groups == glm::uvec3(glm::uvec2(((skyCube >> level) + 7) / 8), 6), "cube reduction");
    }
    for (unsigned tile = 0; tile < skyTiles; ++tile) {
        const auto& op = light[next++];
        check(op.pass == Light::tile && op.snapshot == tile && op.first == (tile == 0) && op.last == (tile + 1 == skyTiles),
              "tile interval");
    }
    check(next + 3 == light.size() && light[next].pass == Light::lobes && light[next + 1].pass == Light::blend &&
          light.back().pass == Light::shine && light.back().snapshot == skyTiles, "lighting publication");

    step(1, false, true);
    check(!work.now.drives && schedule.lighting().size() == 1 && schedule.lighting()[0].pass == Light::shine, "secondary view");
    check(!requests && !work.waits(), "Clear sky requested cloud resources");
    work.release(1);
    sky.clouds.cover = .4f;
    const auto age = work.track.age();
    try {
        schedule.plan(work, 0, sky, camera, {.size = {1920, 1080}}, current, blank,
                      []() -> bool { throw std::invalid_argument("Cloud preparation refused"); });
        check(false, "Cloud allocation refusal swallowed");
    } catch (const std::invalid_argument&) {
        check(work.track.age() == age, "Failed allocation advanced the sky");
    }
    step(0, false);
    check(requests == 1 && work.waits(), "Pending sky readiness");
    check(!work.clouds.on && work.clouds.coming && work.clouds.list.empty(), "pending cloud programs");
    bool partial = false;
    for (unsigned i = 0; i < 80; ++i) {
        step(0, true);
        check(schedule.lighting().front().pass != Light::table, "no atlas refill");
        if (work.now.shine.count && work.now.shine.count < skyTiles) {
            unsigned at = work.now.shine.first;
            for (const auto& op : schedule.lighting())
                if (op.pass == Light::tile)
                    check(op.snapshot == at++ && op.output == work.now.shine.next, "partial tile destination");
            check(at == work.now.shine.first + work.now.shine.count, "partial count");
            partial = true;
        }
    }
    check(partial && work.clouds.on && work.clouds.marched, "warm sky and cloud maps");
    step(1, true, true);
    const auto allocated = [&](unsigned slot) {
        for (unsigned i = 0; i < CLOUD_OWN; ++i)
            if (work.clouds.items[CLOUD_VIEWS + slot * CLOUD_OWN + i].size.x)
                return true;
        return false;
    };
    check(allocated(0) && allocated(1), "Missing independent cloud views");
    work.release(1);
    check(allocated(0) && !allocated(1) && !work.clouds.arrives(1), "Release affected the wrong cloud history");
    camera.eye += glm::vec3(3, 5, 6);
    step(0, true, true);
    check(work.now.drives && schedule.atmosphere().back().pass == Air::view, "camera cut");
    work.track.forget();
    blank = true;
    step(0, true, true);
    check(schedule.atmosphere().front().pass == Air::through && schedule.lighting().front().pass == Light::table, "restart");
}

void refusal() {
    SkyWork work;
    Schedule schedule;
    const auto refuse = [&] {
        unsigned encoded = 0;
        try {
            schedule.prepare(work, 1, true);
            ++encoded;
        } catch (const std::invalid_argument&) {
        }
        check(!encoded && schedule.atmosphere().empty() && schedule.lighting().empty(), "invalid sky published work");
        try {
            (void)schedule.newest();
        } catch (const std::logic_error&) {
            return;
        }
        throw std::runtime_error("invalid sky retained a previous scattering result");
    };
    schedule.prepare(work, 0, true);
    work.now.shine.first = skyTiles;
    work.now.shine.count = 1;
    refuse();
    work.now.shine = {};
    work.now.turns = 4;
    refuse();
    work.now.turns = 1;
    work.now.strips = 1;
    refuse();
    work.now.galaxy = {512, skyGalaxyStrip};
    schedule.prepare(work, 0, false);
    check(schedule.atmosphere()[1].pass == Air::galaxy && schedule.atmosphere()[1].groups.x == 64, "galaxy strips");
    auto& images = work.clouds.items;
    images[CLOUD_WHOLE] = images[CLOUD_WHOLE + 1] = {"sky", SkyShape::flat, SkyFormat::half4, {16, 16, 1}};
    auto& list = work.clouds.list;
    auto& copy = list.after.emplace_back(SkyList::copy(CLOUD_WHOLE, CLOUD_WHOLE + 1, {1, 1, 1}, {15, 15, 0}));
    schedule.prepare(work, 0, false);
    copy.origin.x = UINT32_MAX;
    refuse();
    copy.origin.x = 0;
    copy.uses[0].id = UINT32_MAX;
    refuse();
    copy.uses[0].id = CLOUD_WHOLE;
    copy.count = 1;
    refuse();
    copy.count = 2;
    schedule.prepare(work, 0, false);
    check(schedule.newest() == 1, "retry after malformed transfers");
}
} // namespace

int main() {
    try {
        abandonedViews();
        sequence();
        refusal();
        std::puts("sky schedule: ok");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
