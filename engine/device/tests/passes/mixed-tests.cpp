// SPDX-License-Identifier: MIT
#include "../../passes/mixed.hpp"
#include <glm/ext/matrix_clip_space.hpp>
#include <iostream>

namespace {
using namespace engine::gpu;
namespace mx = passes::mixed;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template<class Action>
void refuse(Action action) {
    try {
        action();
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("Invalid mixed recording accepted");
}

void views() {
    const mx::Inputs images{1, 2, 3, {4, 5}};
    mx::View view{.slot = 0, .samples = 1, .raster = {257, 129}, .output = {257, 129}};
    const mx::Camera simple(view, images, nullptr, 0);
    const auto depth = simple.opaque(false, false);
    require(depth.load == graph::Load::clear && depth.store == graph::Store::discard && depth.clear == 1.f &&
                !simple.prepass && simple.contacts.dispatches().empty() && simple.ambient == mx::Occlusion::off,
            "Unexpected work for simple camera");
    require(simple.opaque(true, true).load == graph::Load::load && simple.opaque(true, true).store == graph::Store::store,
            "Discarded recovered depth or depth needed for glass");
    require(simple.output(6).presents() && simple.output(6).resolve == mx::Resolve::stock, "Wrong window handoff");

    view.slot = 2;
    view.samples = 4;
    view.reverse = true;
    view.output = {513, 257};
    view.occlusion = view.linear = true;
    const mx::Camera late(view, {10, 11, 12, {14, 13}}, nullptr, 0);
    require(late.ambient == mx::Occlusion::next && late.opaque(false, false).store == graph::Store::store &&
                late.clear == 0.f && !late.output(15).presents() && late.output(15).linear,
            "Late occlusion must retain depth for the next field");
    view.current = true;
    refuse([&] { (void)mx::Camera(view, images, nullptr, 0); });
    view.points = true;
    const mx::Camera fresh(view, images, nullptr, 0);
    require(fresh.ambient == mx::Occlusion::current && fresh.drawDepth(false) && !fresh.drawDepth(true) &&
                fresh.opaque(false, false).load == graph::Load::load,
            "Fresh occlusion requires exactly one complete prepass");
    require(fresh.opaque(false, true, true).solid == graph::Access::depthRead &&
                fresh.opaque(false, true, false).solid == graph::Access::depthWrite,
            "Incomplete cutout coverage must still write depth");
    // A wait can abandon this prefix. Binding a missing or overlapping
    // surface cannot produce a presentation or mutate a subsequent view.
    for (auto target : {0, 1, 2, 3, 4, 5})
        refuse([&] { (void)simple.output(target); });
    require(simple.output(6).presents(), "Presentation retry lost the original view");
    for (auto bad : {mx::Inputs{1, 1, 3, {4, 5}}, mx::Inputs{1, 2, 2, {4, 5}}, mx::Inputs{1, 2, 3, {2, 5}},
                     mx::Inputs{1, 2, 3, {4, 4}}, mx::Inputs{1, 2, 3, {0, 5}}})
        refuse([&] { (void)mx::Camera(view, bad, nullptr, 0); });
    view.samples = 2;
    refuse([&] { (void)mx::Camera(view, images, nullptr, 0); });
    view.samples = 1;
    view.spatial = true;
    require(mx::Camera(view, images, nullptr, 0).output(6).resolve == mx::Resolve::spatial, "Spatial resolve lost");
    view.upscale = true;
    refuse([&] { (void)mx::Camera(view, images, nullptr, 0); });
    view.spatial = false;
    require(mx::Camera(view, images, nullptr, 0).output(6).resolve == mx::Resolve::upscale, "Upscale lost");
    view.raster.width = 0;
    refuse([&] { (void)mx::Camera(view, images, nullptr, 0); });
}

void contacts() {
    const mx::View view{.slot = 2, .samples = 4, .raster = {257, 129}, .output = {257, 129}, .reverse = true};
    const mx::Inputs images{1, 2, 3, {4, 5}};
    auto plain = view;
    plain.samples = 1;
    plain.reverse = false;
    const auto projection = glm::perspectiveRH_ZO(1.f, 257.f / 129.f, .1f, 400.f);
    const auto sun = detail::contactPlan(projection, {}, 257, 129, false, 16, {.4f, .8f, -.3f}, true, {}, false, {});
    const mx::Camera sunny(plain, images, &sun, 64 + 257 * 129 * 4);
    const auto dispatches = sunny.contacts.dispatches();
    require(dispatches.size() == 2 && dispatches[0].y == 3 &&
                dispatches[1].y == (detail::contactLines(sun.frames[0]) + 255) / 256,
            "Single-sample sun plan disagrees with the contact shader");

    detail::ContactPlan plan{};
    plan.sun = true;
    plan.count = 2;
    for (auto& f : plan.frames) {
        f.layout = {16, 257, 129, 1};
        f.depth.x = 0;
        f.fans[0] = {0, 0, 3, 2};
        f.lamp.z = 2;
    }
    plan.frames[1].lamp.x = 1;
    constexpr auto bytes = 64 + 257 * 129 * 8;
    const auto check = [&] {
        const mx::Camera camera(view, images, &plan, bytes);
        const auto work = camera.contacts.dispatches();
        require(camera.drawDepth(false) && camera.contacts.coverage == rhi::ByteRange{64, bytes - 64},
                "Contact read has no depth producer or wrong light-buffer range");
        require(work.size() == 3 && work[0].clear && work[0].x == 256 && work[0].y == 5,
                "Contact clear did not cover odd-size packed words");
        for (unsigned i = 1; i < work.size(); ++i)
            require(!work[i].clear && work[i].frame == i - 1 && work[i].x == 256 && work[i].y == 2,
                    "Contact march was merged or reordered");
    };
    check();
    refuse([&] { (void)mx::Camera(view, images, &plan, bytes - 1); });
    plan.frames[1].depth.x = 1.f;
    refuse([&] { (void)mx::Camera(view, images, &plan, bytes); });
    plan.frames[1].depth.x = 0.f;
    plan.frames[1].layout.x++;
    refuse([&] { (void)mx::Camera(view, images, &plan, bytes); });
    plan.frames[1].layout.x--;
    plan.frames[1].fans[0].z = INT32_MAX;
    refuse([&] { (void)mx::Camera(view, images, &plan, bytes); });
    plan.frames[1].fans[0].z = 3;
    check();
    plan.count = 0;
    plan.sun = false;
    require(mx::Camera(view, images, &plan, bytes).contacts.dispatches().size() == 1,
            "A view without selected lamps still clears the reserved coverage");
}

void readers() {
    engine::render::Scene scene;
    scene.materials.resize(2);
    scene.materials[0].shader = 0;
    scene.materials[1].shader = -1;
    scene.materials[1].lobes.transmission = 1;
    scene.draws.resize(2);
    scene.draws[0].material = 0;
    scene.draws[1].material = 1;
    constexpr unsigned reader[]{0}, glass[]{1};
    constexpr std::uint8_t seeing[]{1};
    const auto off = mx::copies(scene, glass, {}, seeing, {}, false, false);
    const auto one = mx::copies(scene, reader, {}, seeing, {}, false, false);
    const auto two = mx::copies(scene, reader, glass, seeing, {}, true, true);
    const auto blend = mx::copies(scene, {}, reader, seeing, {}, false, false);
    require(!off.first && !off.again(true, true), "Disabled transmission still copies");
    require(one.first && one.distance && !one.again(true, false) && one.again(true, true), "Opaque reader copy");
    require(two.first && two.again(true, false) && !two.again(false, false), "Glass saw stale opaque color");
    require(blend.blendedDistance && blend.first && !blend.again(false, false), "Blended reader copy");
}
} // namespace

int main() try {
    views();
    contacts();
    readers();
    std::cout << "Mixed camera recording, coverage and copy checks passed\n";
} catch (const std::exception& e) {
    std::cerr << "Mixed camera test failed: " << e.what() << '\n';
    return 1;
}
