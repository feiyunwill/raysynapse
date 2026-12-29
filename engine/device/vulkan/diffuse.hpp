// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"

namespace engine::gpu::vk {
// A frame packet places the grid header after the local lights on the CPU.
// On the GPU it follows persistent probe and triangle fields instead.
struct DiffuseWork {
    unsigned offset{}, cells{}, rounds{}, grid{}, scratch{}, destination{};
    uint64_t fullPrefix{};
    bool wide{}, reuse{}, lampMoved{};
    std::span<const uint32_t> triangles;
    unsigned distantWord{}, scaleWord{}, flagsWord{}, cloudMask{};

    DiffuseWork() = default;
    template <class Packet>
    DiffuseWork(const Packet& frame, uint64_t capacity)
        : offset(frame.diffuseOffset), cells(frame.diffuseCells), rounds(frame.diffuseField),
          grid(frame.diffuseBegin()), scratch(frame.pointsBegin()), destination(frame.diffuseDestination),
          fullPrefix(capacity), wide(frame.diffuseWide), reuse(frame.diffuseReuse),
          lampMoved(frame.lampMoved), triangles(frame.diffuseUpload), distantWord(frame.distantWord),
          scaleWord(frame.distantWord + frame.distantScale),
          flagsWord(frame.diffuseOffset + frame.bounceFlags), cloudMask(frame.bounceClouds) {}
};

class DiffusePass {
  public:
    DiffusePass(Context&, const Config&, const Buffer& constants, std::string_view airPrefix = {});
    // Raster and shadow profile changes keep the same scene and shared CPU cache.
    void retain(const DiffusePass& previous) noexcept { live = previous.live; }
    const Buffer& prepare(Context&, const DiffuseWork&, std::span<const uint32_t> words,
                          VkDeviceSize required, VkDescriptorSet scene, const Buffer* cloudShadow = nullptr,
                          const Buffer* skyShares = nullptr, float skyScale = 1.f);
    // A volume can update a lamp after upload, before the probes sample it.
    void uploadLights(VkCommandBuffer) const;
    void encode(VkCommandBuffer, const DiffuseWork&) const;
    void submitted() noexcept { live.swap(next); }

  private:
    enum Kernel { seed, step, back, smooth, wide, field, snapshot, count };
    SetLayout bindings;
    Layout layout;
    std::array<Program, count> kernels;
    Buffer upload, clearSky;
    const Buffer* shares{};
    VkDeviceSize distant{};
    std::shared_ptr<Buffer> live, next;
    std::array<VkBufferCopy, 3> copies{};
    unsigned regions = 0;
    Pool pool;
    VkDescriptorSet set{};
};
} // namespace engine::gpu::vk
