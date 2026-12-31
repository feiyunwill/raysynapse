// SPDX-License-Identifier: MIT
#include "../../passes/reconstruction.hpp"
#include <cstdio>
#include <limits>

namespace {
using namespace engine::gpu::passes::reconstruction;
using Tier = engine::gpu::UpscaleFormatTier;
using R = Resource;
using P = Pass;

void check(bool valid, const char *message) {
  if (!valid)
    throw std::runtime_error(message);
}
template <class F> void refuse(F test) {
  try {
    test();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("Accepted invalid reconstruction input");
}

constexpr Extent render{129, 95}, output{385, 285};
void dispatches() {
  const Schedule schedule(render, output);
  const auto reduction = schedule.reduction();
  check(reduction.mipCount == 7 && reduction.numWorkGroups == 6,
        "Odd SPD reduction");
  constexpr Dispatch expected[] = {{P::clear, {108, 1}},
                                   {P::prepareInputs, {17, 12}},
                                   {P::lumaTile, {3, 2}},
                                   {P::lumaGlobal, {1, 1}},
                                   {P::shadingPyramid, {3, 2}},
                                   {P::shadingChange, {8, 6}},
                                   {P::prepareReactivity, {17, 12}},
                                   {P::lumaInstability, {17, 12}},
                                   {P::accumulate, {49, 36}}};
  check(schedule.steps().size() == std::size(expected), "Full dispatch count");
  for (unsigned i = 0; i != std::size(expected); ++i) {
    const auto &step = schedule.steps()[i];
    check(step.program().pass == expected[i].pass &&
              step.groups == expected[i].groups,
          "Dispatch or grid changed");
  }
  const Schedule small({64, 127}, output), tall({64, 128}, output),
      large({16384, 16384}, {16384, 16384});
  check(small.steps().size() == 8 && small.steps()[3].pass == P::shadingPyramid,
        "Spurious global reduction");
  check(tall.steps().size() == 9 && tall.steps()[3].pass == P::lumaGlobal,
        "Lost global reduction");
  check(large.steps().front().groups == Extent{256, 4096} &&
            large.reduction().mipCount == 12,
        "Clear grid or SPD cap");
  refuse([] { Schedule({63, 64}, output); });
  refuse([] { Schedule(render, {128, 95}); });
  refuse([] { Schedule(render, {16385, 95}); });
}

void resources() {
  constexpr std::array pairs{
      std::pair{R::previousColorHistory, R::newColorHistory},
      std::pair{R::previousLuma, R::currentLuma},
      std::pair{R::previousLumaHistory, R::newLumaHistory},
      std::pair{R::previousAccumulation, R::newAccumulation}};
  for (unsigned parity : {0u, 1u})
    for (auto [old, next] : pairs) {
      check(physical(old, parity) == Physical{old, parity},
            "History read slot");
      check(physical(next, parity) == Physical{old, 1 - parity},
            "History write slot");
    }
  check(physical(R::instability, 1) == physical(R::farthestDepth, 0),
        "Nonoverlapping depth storage");
  for (auto view : {R::shadingPyramid, R::shadingMip1, R::shadingMip2})
    check(physical(view, 1) == Physical{R::shadingMip0, 0} && !owned(view),
          "Mip view duplicated its parent");
  check(!owned(R::result), "Result must be borrowed");
  refuse([] { (void)physical(R::locks, 2); });
  refuse([] { (void)physical(static_cast<R>(255), 0); });
  for (auto tier : {Tier::narrow, Tier::wide}) {
    unsigned count = 0;
    for (const auto &entry : fsr::resourceInfos) {
      if (!owned(entry.resource))
        continue;
      const auto spec = storage(entry, render, output, tier);
      count += entry.copies;
      if (entry.resource == R::shadingMip0)
        check(spec.levels == 3 && spec.size == Extent{64, 47} &&
                  spec.format == (tier == Tier::narrow
                                      ? fsr::Format::rg16Float
                                      : fsr::Format::rgba16Float),
              "Pyramid format or dimensions");
      if (entry.resource == R::locks)
        check(spec.bufferBytes == 109728, "Packed locks need a tail word");
      if (entry.resource == R::reconstructedDepth)
        check(spec.bufferBytes == 49020, "Reconstructed depth size");
      if (entry.resource == R::frameInfo)
        check(spec.bufferBytes == 16, "Frame info size");
    }
    check(count == 19, "Allocation count");
  }
  refuse(
      [] { (void)storage(fsr::resourceInfos[0], render, output, Tier::none); });
}

void publication() {
  const Schedule schedule(render, output);
  const fsr::Constants camera{.deviceToViewDepth = {0, 1, 1, 1},
                              .tanHalfFov = 1,
                              .deltaPreExposure = 2};
  History history;
  auto first = camera;
  schedule.prepare(first, output, history);
  check(first.reset && first.frameIndex == 0 && first.deltaPreExposure == 1 &&
            history.clearImage(R::previousLuma, 0),
        "Cold start");
  check(first.sceneAttachmentSize[0] == 385 &&
            first.previousRenderSize[0] == 129 &&
            first.maxUpscaleSize[1] == 285,
        "Active rectangle");
  history.submitted(first.frameIndex);
  auto abandoned = camera;
  schedule.prepare(abandoned, output, history);
  auto retry = camera;
  schedule.prepare(retry, output, history);
  check(history.previous == 1 && !retry.reset && retry.frameIndex == 1 &&
            retry.frameIndex == abandoned.frameIndex &&
            retry.deltaPreExposure == 2,
        "Abandoned recording advanced history");
  history.submitted(retry.frameIndex);
  history.reset = true;
  auto cut = camera;
  schedule.prepare(cut, output, history);
  check(cut.reset && cut.frameIndex == 0 && cut.deltaPreExposure == 2 &&
            history.clearImage(R::lumaSummary, 0) &&
            history.clearImage(R::previousAccumulation, 0) &&
            !history.clearImage(R::previousAccumulation, 1) &&
            !history.clearImage(R::previousLuma, 0) &&
            !history.clearImage(R::previousColorHistory, 0),
        "Cut clear set");
  history.submitted(cut.frameIndex);
  auto invalid = [&](auto change) {
    auto frame = camera;
    change(frame);
    refuse([&] { schedule.prepare(frame, output, history); });
  };
  invalid([](auto &c) { c.deviceToViewDepth[2] = 0; });
  invalid([](auto &c) {
    c.previousJitter[1] = std::numeric_limits<float>::quiet_NaN();
  });
  invalid([](auto &c) { c.jitter[0] = 1.01f; });
  invalid([](auto &c) { c.motionVectorScale[0] = 2; });
  invalid([](auto &c) { c.motionVectorJitterCancellation[1] = .1f; });
  invalid([](auto &c) { c.deltaTime = 1.1f; });
  invalid([](auto &c) { c.reset = 2; });
  refuse([&] { schedule.prepare(retry, {128, 95}, history); });
  check(history.previous == 1 && !history.reset && history.age == 0,
        "Invalid frame changed published history");
}

void bindings() {
  const Images scene{1, 2, 3, 4, 5, 6};
  std::array<Object, allocations.size()> objects{};
  for (unsigned i = 0; i != objects.size(); ++i) {
    const auto &a = allocations[i];
    objects[i] = {a.slot, a.levels ? 10u + i : 0u, a.levels ? 0u : 10u + i};
    check(index(a.slot.base, a.slot.copy) == i, "Wrong allocation order");
  }
  const auto bind = [](const auto &set, Images inputs) {
    checkBindings(inputs, set.size(), [&](unsigned i) { return set[i]; });
  };
  bind(objects, scene);
  refuse([&] { bind(std::span(objects).first(18), scene); });
  for (auto id : {scene.color, scene.depth, scene.motion, scene.exposure, scene.masks}) {
    auto invalid = scene;
    invalid.result = id;
    refuse([&] { bind(objects, invalid); });
  }
  auto wrong = [&](auto change) {
    auto set = objects;
    change(set);
    refuse([&] { bind(set, scene); });
  };
  wrong([](auto &set) { set[0].image = 0; });
  wrong([](auto &set) { std::swap(set[0], set[1]); });
  wrong([](auto &set) { set[0].image = set[1].image; });
  wrong([](auto &set) { set[0].buffer = 17; });
  wrong([&](auto &set) { set[0].image = scene.result; });
  wrong([&](auto &set) { set[0].image = scene.color; });
  wrong([](auto &set) {
    set[index(R::locks, 0)].buffer = set[index(R::frameInfo, 0)].buffer;
  });
  for (unsigned parity : {0u, 1u}) {
    check(index(R::newColorHistory, parity) == index(R::previousColorHistory, 1 - parity),
          "Wrong history descriptor");
    check(index(R::instability, parity) == index(R::farthestDepth, parity),
          "Depth alias lost");
    for (auto r : {R::shadingMip0, R::shadingMip1, R::shadingMip2})
      check(index(r, parity) == index(R::shadingPyramid, parity) && singleMip(r) &&
                mip(r) == unsigned(r) - unsigned(R::shadingMip0),
            "Pyramid view not in its parent");
  }
  refuse([] { (void)index(R::color, 0); });
  refuse([] { (void)index(R::result, 0); });
}

void recording() {
  const Schedule schedule(render, output);
  const fsr::Constants input{.deviceToViewDepth = {0, 1, 1, 1}, .tanHalfFov = 1};
  Recording track;
  unsigned callbacks = 0;
  const auto encode = [&](unsigned previous, float age, unsigned clears, bool fail = false) {
    unsigned next = 0, levels = 0;
    bool sentinel = false;
    const auto begin = [&](const Frame &frame) {
      ++callbacks;
      check(frame.history.previous == previous && frame.constants.frameIndex == age,
            "Stale age or wrong history selection");
      frame.initialize([&](unsigned i, unsigned count) {
        check(!sentinel, "Late clear after reset sentinel");
        if (clears == 2)
          check(i == index(R::previousAccumulation, previous) || i == index(R::lumaSummary, 0),
                "Cut erased retained history");
        levels += count;
      }, [&](unsigned i) {
        check(!sentinel && i == index(R::frameInfo, 0), "Reset wrote the wrong buffer");
        sentinel = true;
      });
    };
    const auto invoke = [&](const Dispatch &step, unsigned parity) {
      check(levels == clears && sentinel == bool(clears), "Wrong reset work");
      check(parity == previous && step.pass == schedule.steps()[next++].pass,
            "Dispatch order or parity");
      if (fail && step.pass == P::shadingChange)
        throw std::invalid_argument("Interrupted encoder");
    };
    return track.encode(schedule, output, input, begin, invoke, [&] {
      check(next == schedule.steps().size(), "Result published too early");
    });
  };
  refuse([&] { (void)encode(0, 0, 18, true); });
  check(!track.busy() && !track.submitted(0), "Failed dispatch published");
  const auto abandoned = encode(0, 0, 18);
  refuse([&] { track.reset(); });
  Recording second;
  const auto foreign = second.encode(schedule, output, input, [](const auto &) {},
                                     [](const auto &, unsigned) {}, [] {});
  check(!track.submitted(foreign) && !second.discard(abandoned) && second.discard(foreign),
        "Two views accepted each other's tickets");
  check(track.discard(abandoned), "Discard refused");
  const auto retry = encode(0, 0, 18);
  check(retry != abandoned && !track.submitted(abandoned) && !track.discard(abandoned) &&
            track.submitted(retry) && !track.submitted(retry),
        "Stale ticket advanced history");
  check(track.submitted(encode(1, 1, 0)), "Warm frame failed");
  track.reset();
  check(track.submitted(encode(0, 0, 2)), "Cut failed");
  track.retire();
  const auto replacement = encode(0, 0, 18);
  check(!track.submitted(retry) && track.submitted(replacement) && callbacks == 6,
        "A retired ticket survived replacement");
}

void uploads() {
  const Schedule schedule(render, output);
  const fsr::Constants input{.deviceToViewDepth = {0, 1, 1, 1}, .tanHalfFov = 1};
  Recording track;
  Uploads<2> slots;
  std::uint64_t completed = 7, latest = 8;
  unsigned writes = 0;
  const auto encode = [&](unsigned flight, unsigned previous) {
    slots.begin(track, flight, latest, [&](auto serial) { return completed >= serial; });
    return track.encode(schedule, output, input, [&](const Frame &frame) {
      check(frame.history.previous == previous, "Rejected submission advanced history");
      ++writes;
    }, [](const auto &, unsigned) {}, [] {});
  };
  const auto accept = [&](auto ticket, auto serial) {
    return slots.submitted(track, ticket, serial, latest);
  };
  refuse([&] { (void)encode(2, 0); });
  const auto first = encode(0, 0);
  refuse([&] { (void)encode(1, 0); });
  // Transfer 9 precedes the camera list at 10. Another list at 11
  // is already queued by the time the camera owner reports its ticket.
  latest = 11;
  Uploads<2> replacement;
  check(!replacement.submitted(track, first, 9, latest), "Unrelated upload allocation accepted a ticket");
  check(!accept(first, 0u) && !accept(first, completed) && !accept(first, 8u) &&
            !accept(first, 12u) && !accept(first + 1, 10u) && track.pending() == first,
        "A stale or unissued fence consumed a recording");
  check(accept(first, 10u) && !accept(first, 11u), "Delayed notification or duplicate");
  completed = 9;
  refuse([&] { (void)encode(0, 1); });
  check(writes == 1, "Overwrote upload data before its reader finished");
  const auto skipped = encode(1, 1);
  check(track.discard(skipped), "Failed to abandon an upload");
  const auto retry = encode(1, 1);
  latest = 12;
  check(!accept(skipped, latest) && accept(retry, latest), "Discard affected retry");
  completed = 10;
  track.reset();
  refuse([&] { (void)encode(1, 0); });
  check(track.discard(encode(0, 0)) && writes == 4, "Finished flight stayed blocked");
  track.retire();
  replacement.begin(track, 1, latest, [](auto) { return false; });
}
} // namespace

int main() {
  dispatches();
  resources();
  publication();
  bindings();
  recording();
  uploads();
  std::puts("FSR reconstruction schedule passed");
}
