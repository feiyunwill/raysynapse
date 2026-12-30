// SPDX-License-Identifier: MIT
#include "../../passes/rays.hpp"
#include "../../transport.hpp"
#include <iostream>

namespace {
using namespace engine::gpu;
namespace rays = passes::rays;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template<class Error, class F>
void refuse(F fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Invalid ray work accepted");
}

void transport() {
    using enum rays::Route;
    for (bool supported : {false, true}) {
        require(rays::select(Tracing::raster, supported) == raster, "Raster changed on capable hardware");
        require(rays::select(Tracing::automatic, supported) == (supported ? queries : raster), "Automatic route");
        require(rays::select(Tracing::required, supported) == (supported ? queries : refused), "Required route");
    }
    refuse<std::runtime_error>([] { (void)rays::transport(Tracing::required, "Missing query programs"); });
    require(!rays::transport(Tracing::automatic, "Missing query programs") &&
                rays::transport(Tracing::required, nullptr), "Program recovery");

    Quality q{.tracing = Tracing::required, .photometric = true};
    refuse<std::invalid_argument>([&] { rays::browser(q.tracing); });
    require(!q.shadowPages, "Rejected request changed the camera");
    q.tracing = Tracing::automatic;
    rays::browser(q.tracing);
    detail::resolveShadowFallback(q, false);
    require(q.shadowPages == 48 && q.pageSize == 256, "Automatic browser fallback lost local-light pages");
    Quality motion{.tracing = Tracing::automatic, .photometric = true, .differentialMotion = true};
    rays::browser(motion.tracing);
    detail::resolveShadowFallback(motion, false);
    require(!motion.shadowPages, "Motion-only fallback reserved shadow pages");
}

void hierarchy() {
    require(rays::admit(0, 700'000) && !rays::admit(700'000, 1) &&
                rays::admit(250'000, 250'000) && !rays::admit(250'000, 250'001), "Incremental work bound");
    const std::vector<std::uint64_t> old{7, 9}, moved{7, 10}, none{};
    require(!rays::rebuild(false, old, old) && rays::rebuild(true, old, old), "Refit needs top-level build");
    require(rays::rebuild(false, moved, old) && rays::rebuild(false, none, old) &&
                !rays::rebuild(false, none, none), "Instance changes or empty scene");
    refuse<std::invalid_argument>([] { (void)rays::Scratch(0); });
    refuse<std::invalid_argument>([] { (void)rays::Scratch(33); });
    rays::Scratch space(256);
    require(space.place(13) == 0 && space.place(70) == 256 && space.peak() == 326, "Concurrent builds overlap");
    require(space.place(128, true) == 0 && space.peak() == 326, "Top-level scratch peak");
    refuse<std::logic_error>([&] { (void)space.place(12); });
    rays::Scratch large(64);
    require(large.place(12) == 0 && !large.place(UINT64_MAX) && large.peak() == 12, "Scratch overflow mutated plan");
    require(large.place(1024, true) == 0 && large.peak() == 1024, "Larger top-level peak");
}

void shadows() {
    const auto off = rays::shadows(false, "not reserved", false, 0);
    require(!off.drawn && off.reason.empty() && !rays::contact(false, off), "Off result");
    const auto pending = rays::shadows(true, rays::building, true, 0);
    require(!pending.drawn && pending.reason == rays::building && rays::contact(true, pending), "Pending tree fallback");
    const auto hidden = rays::shadows(true, {}, false, 0);
    require(!hidden.drawn && hidden.reason == rays::noLight && rays::contact(true, hidden),
            "No visible lamp must leave the contact pass available");
    for (auto active : {rays::shadows(true, {}, true, 0), rays::shadows(true, {}, false, 3)})
        require(active.drawn && active.reason.empty() && !rays::contact(true, active), "Two writers to packed masks");

    constexpr auto pixels = 257 * 129;
    for (auto samples : {1u, 4u}) {
        const auto batch = rays::layout(257, 129, samples, 2048, 12 * pixels);
        require(batch && batch->coverage == rhi::ByteRange{2048, 8 * pixels} && batch->scratch == 12 * pixels,
                "Shadow sample allocation");
        for (auto cuts : {false, true}) {
            const std::array<std::string_view, 4> names{
                samples == 4 ? "ray-depth4" : "ray-depth",
                cuts ? "ray-first-cut" : "ray-first", cuts ? "ray-edge-cut" : "ray-edge", "ray-smooth"};
            unsigned count = 0;
            batch->record(cuts, [&](rays::Step step, rhi::Extent groups) {
                require(groups == rhi::Extent{33, 17} && count < names.size(), "Expected ceil-divided render extent");
                require(rays::program(step.kernel, batch->samples, step.cutouts) == names[count],
                        "Wrong program, order or occurrence");
                require(step.final() == (count == 3), "Visibility before query filtering finished");
                ++count;
            });
            require(count == names.size(), "Missing shadow work");
        }
    }
    require(!rays::layout(0, 1, 1, 0, UINT64_MAX) && !rays::layout(8, 8, 2, 0, UINT64_MAX) &&
                !rays::layout(8, 8, 1, 1, UINT64_MAX) && !rays::layout(UINT32_MAX, 8, 1, 0, UINT64_MAX),
            "Invalid extent, format or placement");
    require(!rays::layout(257, 129, 1, 0, 12 * pixels - 1) &&
                !rays::layout(257, 129, 1, 4 * pixels + 4, 12 * pixels) &&
                !rays::layout(257, 129, 1, UINT64_MAX - 3, UINT64_MAX), "Unaddressable work or light tail");
}
} // namespace

int main() try {
    transport();
    hierarchy();
    shadows();
    std::cout << "Ray route, hierarchy, fallback and native shadow dispatch checks passed\n";
} catch (const std::exception& e) {
    std::cerr << "Ray route test failed: " << e.what() << '\n';
    return 1;
}
