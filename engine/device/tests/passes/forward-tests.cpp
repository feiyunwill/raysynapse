// SPDX-License-Identifier: MIT
#include "../../passes/forward.hpp"
#include "../../cull.hpp"
#include <algorithm>
#include <iostream>

namespace {
using namespace engine;
namespace fw = gpu::passes::forward;
constexpr auto noCommands = [] { return fw::Commands{}; };

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template<class Error, class Call> void reject(Call call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Forward work should have been rejected");
}

render::FramePacket<> packet(unsigned w = 97, unsigned h = 63) {
    render::FramePacket<> frame;
    frame.view.screen = {float(w), float(h), 0, 0};
    frame.instances.resize(4);
    frame.opaque = {3, 0};
    frame.transparent = {1, 2};
    return frame;
}

void direct() {
    fw::Display display;
    const gpu::Lighting light{.clear = {.1f, .2f, .3f, .4f}};
    auto frame = packet();
    auto prepare = [&] { return display.window(frame, light, {97, 63}, 4, false); };
    auto view = prepare();
    require(view.clear == light.clear && view.instances.data() == frame.instances.data() &&
                view.uniforms.viewProjection == frame.view.viewProjection,
            "Frame constants or input views changed");
    bool selected = false, dispatched = false;
    view.cull(noCommands, [&] {
        selected = true;
        return fw::Selection{frame.opaque, true};
    });
    view.dispatch(noCommands, [&] { dispatched = true; });
    require(!selected && !dispatched, "Direct view called the culler");
    unsigned calls = 0;
    auto emit = [&](auto ids, bool blended, bool indirect) {
        require(!indirect && blended == (calls == 1) &&
                    std::ranges::equal(ids, blended ? frame.transparent : frame.opaque),
                "Forward pass order or draw IDs");
        ++calls;
    };
    view.draw(noCommands, emit);
    require(calls == 2, "Missing direct draws");
    reject<std::logic_error>([&] { view.draw(noCommands, emit); });
    reject<std::logic_error>([&] { display.recorded(view); });

    auto invalid = [&] { reject<std::invalid_argument>([&] { (void)prepare(); }); };
    frame.gpuDriven = true;
    invalid();
    frame = packet();
    frame.view.sampling = render::Sampling::temporal;
    invalid();
    frame = packet();
    frame.wireframe = {true};
    invalid();
    frame = packet();
    frame.transparent[1] = 4;
    invalid();
    frame = packet();
    frame.instances.pop_back();
    invalid();
    frame = packet();
    frame.opaque.clear();
    frame.transparent.clear();
    auto empty = prepare();
    empty.draw(noCommands, emit);
    require(calls == 2, "Empty scene emitted draws");
    display.rendered();
    reject<std::invalid_argument>([&] { (void)display.window(frame, light, {0, 0}, 4, false); });
    require(display.canCapture(), "Refusal cleared the previous capture");
    display.resized();
    require(!display.canCapture(), "Stale capture after resize");
}

void culling() {
    fw::Display display;
    constexpr auto stride = sizeof(gpu::cull::RootIndexed);
    display.bindArguments(17, 2 * stride, stride);
    fw::Commands args{17, 2};
    auto commands = [&] { return args; };
    auto frame = packet();
    frame.gpuDriven = true;
    auto prepare = [&] { return display.window(frame, {}, {97, 63}, 4, true); };
    auto view = prepare();
    unsigned writes = 0, calls = 0;
    auto write = [&] { ++writes; };
    auto emit = [&](auto ids, bool blended, bool indirect) {
        require(writes == 1 && blended == (calls == 1) && indirect == !blended &&
                    std::ranges::equal(ids, blended ? frame.transparent : frame.opaque),
                "Indirect draw before dispatch or incorrect transparency");
        ++calls;
    };
    reject<std::logic_error>([&] { view.dispatch(commands, write); });
    reject<std::logic_error>([&] { view.draw(commands, emit); });
    view.cull(commands, [] { return true; }, [] { return std::span<const unsigned>{}; });
    reject<std::logic_error>([&] { view.draw(commands, emit); });
    require(view.indirect() && calls == 0 && writes == 0, "Culling refusal had side effects");
    ++args.object;
    reject<std::logic_error>([&] { view.dispatch(commands, write); });
    --args.object;
    view.dispatch(commands, write);
    reject<std::logic_error>([&] { view.dispatch(commands, write); });
    --args.count;
    reject<std::logic_error>([&] { view.draw(commands, emit); });
    ++args.count;
    view.draw(commands, emit);
    require(calls == 2, "Missing indirect or transparent draws");

    auto failed = prepare();
    failed.cull(commands, [&] { return fw::Selection{frame.opaque, true}; });
    reject<std::runtime_error>([&] {
        failed.dispatch(commands, [&] {
            if (writes == 1)
                throw std::runtime_error("Rejected write");
        });
    });
    reject<std::logic_error>([&] { failed.draw(commands, emit); });

    const std::array survivors{0u};
    args.count = survivors.size();
    for (bool indirect : {false, true}) {
        auto compact = prepare();
        if (indirect)
            compact.cull(commands, [&] { return fw::Selection{survivors, true}; });
        else
            compact.cull(commands, [] { return false; }, [&]() -> std::span<const unsigned> { return survivors; });
        compact.dispatch(commands, write);
        compact.draw(commands, [&](auto ids, bool blended, bool useArguments) {
            require(useArguments == (indirect && !blended) &&
                        (blended ? std::ranges::equal(ids, frame.transparent) : std::ranges::equal(ids, survivors)),
                    "Fallback or compacted draw mismatch");
            ++calls;
        });
    }
    require(calls == 6 && writes == 2, "Fallback dispatch or missing draw");
}

void arguments() {
    fw::Display display;
    constexpr auto stride = sizeof(gpu::cull::Indexed);
    auto frame = packet();
    frame.gpuDriven = true;
    auto prepare = [&] { return display.window(frame, {}, {97, 63}, 4, true); };
    auto select = [&] { return fw::Selection{frame.opaque, true}; };
    fw::Commands args{45, 1};
    auto commands = [&] { return args; };
    auto invalid = [&] { reject<std::invalid_argument>([&] { prepare().cull(commands, select); }); };
    invalid();
    reject<std::invalid_argument>([&] { display.bindArguments(0, stride, stride); });
    reject<std::invalid_argument>([&] { display.bindArguments(45, stride - 1, stride); });
    reject<std::invalid_argument>([&] { display.bindArguments(45, stride, 4); });
    display.bindArguments(45, stride, stride);
    reject<std::logic_error>([&] { display.bindArguments(46, stride, stride); });
    args.count = 0;
    invalid();
    args.count = 2; // Two IDs but only space for one compacted command.
    invalid();
    args.count = SIZE_MAX;
    invalid();
    args.count = 1;
    auto old = prepare();
    old.cull(commands, select);
    unsigned writes = 0, draws = 0;
    auto write = [&] { ++writes; };
    auto emit = [&](auto, bool, bool) { ++draws; };
    old.dispatch(commands, write);
    auto current = prepare();
    current.cull(commands, select);
    reject<std::logic_error>([&] { old.draw(commands, emit); });
    current.dispatch(commands, write);
    current.draw(commands, emit);
    require(writes == 2 && draws == 2, "Overwritten indirect arguments reached an earlier view");
    std::array<unsigned, 1> survivors{0};
    auto fallback = [&] { return fw::Selection{survivors, false}; };
    auto first = prepare();
    first.cull(noCommands, fallback);
    auto second = prepare();
    survivors[0] = 3;
    second.cull(noCommands, fallback);
    reject<std::logic_error>([&] { first.draw(noCommands, emit); });
    unsigned visible = 0;
    second.draw(noCommands, [&](auto ids, bool blended, bool indirect) {
        require(!indirect && (blended || (ids.size() == 1 && ids[0] == 3)), "Fallback list changed");
        ++visible;
    });
    require(draws == 2 && visible == 2, "Overwritten CPU survivors reached an earlier view");
    frame.opaque.clear();
    args.count = 0;
    auto transparent = prepare();
    transparent.cull(commands, select);
    transparent.dispatch(commands, write);
    transparent.draw(commands, emit);
    require(writes == 2 && draws == 3, "An empty command list accessed indirect arguments");
}

void views() {
    fw::Display display, other;
    std::array list{gpu::RenderTarget{97, 63, 1}, gpu::RenderTarget{151, 89}};
    auto make = [&] { return display.targets(list, 2, 4096, false); };
    reject<std::logic_error>([&] { (void)display.targets(list, 2, 4096, true); });
    const auto abandoned = make();
    const auto set = make();
    require(set.changed && set.monitors, "Missing monitor descriptors");
    reject<std::logic_error>([&] { display.install(abandoned); });
    reject<std::logic_error>([&] { other.install(set); });
    display.install(set);
    reject<std::logic_error>([&] { display.install(set); });
    list[0].clearHint.a = 0;
    require(!make().changed, "Clear hint caused a replacement");
    list[0].clearHint.a = -1;
    reject<std::invalid_argument>([&] { (void)make(); });
    list[0].clearHint.a = 1;

    unsigned rendered = 0;
    auto record = [&](unsigned id) {
        const auto& shape = list[id];
        const auto frame = packet(shape.width, shape.height);
        auto view = display.target(id, set.images[id], frame, {}, 4);
        require(view.monitors == (id == 1) && view.extent == gpu::rhi::Extent{shape.width, shape.height},
                "Monitor sampled itself or used another view's extent");
        reject<std::logic_error>([&] { display.recorded(view); });
        view.draw(noCommands, [](auto, bool, bool) {});
        reject<std::logic_error>([&] { other.recorded(view); });
        display.recorded(view);
        reject<std::logic_error>([&] { display.recorded(view); });
        ++rendered;
    };

    auto invalid = packet();
    invalid.gpuDriven = true;
    reject<std::invalid_argument>([&] { (void)display.target(0, set.images[0], invalid, {}, 4); });
    reject<std::invalid_argument>([&] { (void)display.target(0, set.images[1], packet(), {}, 4); });
    require(!display.drawn()[0], "Rejected target marked drawn");
    record(0);
    require(display.drawn()[0] && !display.drawn()[1], "Monitor write contaminated another view");
    reject<std::logic_error>([&] { (void)make(); });
    reject<std::logic_error>([&] { (void)display.window(packet(), {}, {97, 63}, 4, false); });
    auto check = [&](const gpu::Hud& hud) { gpu::detail::checkHud(hud.quads(), {}, display.drawn()); };
    reject<std::logic_error>([&] { check(gpu::Hud{}.target(1, {0, 0, 12, 12})); });

    record(1);
    // Both packets have been destroyed before the host retries the HUD.
    reject<std::invalid_argument>([&] { check(gpu::Hud{}.target(2, {0, 0, 12, 12})); });
    gpu::Hud hud;
    hud.target(1, {0, 0, 24, 24});
    check(hud);
    const auto first = display.submitted(hud);
    require(!display.canCapture() && display.stats().views == 0, "Early publication");
    reject<std::logic_error>([&] { other.presented(first); });
    display.presented(first);
    reject<std::logic_error>([&] { display.presented(first); });
    const auto stats = display.stats();
    require(rendered == 2 && stats.views == 2 && stats.quads == 1 && stats.batches == 1 && display.canCapture(),
            "HUD retry rerendered a view or lost statistics");

    record(1);
    display.missed();
    require(display.stats().views == 2 && display.canCapture(), "Surface miss altered displayed output");
    check(hud);
    record(1);
    const auto skipped = display.submitted(hud);
    require(skipped.stats.views == 1, "Surface miss accumulated extra views");
    display.missed();
    const auto next = display.submitted(hud);
    reject<std::logic_error>([&] { display.presented(skipped); });
    display.presented(next);
    require(display.stats().views == 0, "Failure after submission duplicated a view");

    for (unsigned i = 0; i < 4 * gpu::maxTargets; ++i)
        record(0);
    reject<std::logic_error>([&] { record(0); });
    display.presented(display.submitted(hud));
    require(display.stats().views == 4 * gpu::maxTargets, "Lost recorded views");
    display.install(display.targets({}, 2, 4096, false));
    require(display.drawn().empty(), "Targets not cleared");
    display.install(make());
    reject<std::invalid_argument>([&] { (void)display.target(0, set.images[0], packet(), {}, 4); });
    reject<std::logic_error>([&] { check(hud); });
}
} // namespace

int main() try {
    direct();
    culling();
    arguments();
    views();
    std::cout << "Forward recording and display tests passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
