// SPDX-License-Identifier: MIT
#pragma once

#include "geometry.hpp"

namespace engine::gpu::vk {
class Pages;
// One light map for the current submission. Each camera keeps a separate
// pair of histories. Wait, then upload the instances before calling render.
class TransportPasses {
  public:
    TransportPasses(Context&, const Config&, const Quality&, const Geometry&, Pages* pages = nullptr);
    ~TransportPasses();

    void resize(VkExtent2D);
    void setTargets(std::span<const RenderTarget> targets, const Geometry&);
    float beginExposure(unsigned view, float gain, bool cut, const Effects&);
    [[nodiscard]] std::optional<ExposureReading> reading(unsigned view) const;
    [[nodiscard]] bool contactShadows() const;
    [[nodiscard]] unsigned contactLamps() const;
    void render(const render::FramePacket<1>& packet, const detail::Constants& constants,
                const Lighting& light, const Effects& effects, const Geometry& geometry,
                const Hud* hud = nullptr, std::span<const uint32_t> lightWords = {}, unsigned view = 0,
                FrameStats::Totals* stats = nullptr, bool effectCut = false,
                std::span<const uint32_t> shadowWords = {});
    void present(const Hud&, glm::vec4 clear, const Geometry&);
    [[nodiscard]] const Image& display() const;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
