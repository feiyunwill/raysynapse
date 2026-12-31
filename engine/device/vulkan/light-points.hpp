// SPDX-License-Identifier: MIT
#pragma once

#include "diffuse.hpp"
#include "../light-points.hpp"
#include "../transport.hpp"
#include <functional>

namespace engine::gpu::vk {
// A 4x4 pixel block can hold points on two distinct surfaces. They live at
// the end of the camera's light buffer, after the probe update is complete.
class LightPointPass {
    VkDevice device;
    SetLayout bindings;
    Layout layout;
    Program place, probes, shade, smooth;
    Sampler nearest;
    std::array<Buffer, Context::maxFlights> uniforms;
    Pool pool;
    std::array<VkDescriptorSet, Context::maxFlights> sets{};
    unsigned activeSlot = 0;
    bool reverse;
    detail::LightPointSelection work;
    VkDeviceSize required{};

  public:
    LightPointPass(Context&, const Config&, const Quality&);
    // Called after the slot fence completes, before allocating the
    // light buffer. Decide fit at full scene capacity so edits cannot toggle it.
    // `depthHolds` is asked only while occlusion would go to the points.
    [[nodiscard]] uint64_t prepare(const Effects&, const detail::Constants&, VkExtent2D viewport,
                                   const std::function<bool()>& depthHolds, const DiffuseWork&, unsigned firstByte,
                                   uint64_t fullPrefixBytes, uint64_t limit, unsigned flight = 0);
    [[nodiscard]] LightPointState state() const { return work.selected; }
    [[nodiscard]] const detail::LightPointSelection& plan() const { return work; }
    void bind(const Image& depth, const Buffer& lights);
    // Between the complete depth prepass and any other consumer of that depth.
    // Traced points are filtered separately by the camera's occlusion pass.
    void encode(VkCommandBuffer) const;
};
} // namespace engine::gpu::vk
