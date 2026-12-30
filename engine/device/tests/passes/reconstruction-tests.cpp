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
    unsigned allocations = 0;
    for (const auto &entry : fsr::resourceInfos) {
      if (!owned(entry.resource))
        continue;
      const auto spec = storage(entry, render, output, tier);
      allocations += entry.copies;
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
    check(allocations == 19, "Allocation count");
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
} // namespace

int main() {
  dispatches();
  resources();
  publication();
  std::puts("FSR reconstruction schedule passed");
}
