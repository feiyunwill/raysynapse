// SPDX-License-Identifier: MIT
#pragma once

#include "geometry.hpp"
#include "../ray-shadows.hpp"

namespace engine::gpu::vk {
struct RayInputs {
    std::span<const render::shadows::State> casters;
    std::span<const uint8_t> levels;
    std::span<const clusters::Choice> choices;
};

// One bottom-level tree per distinct range of indices. The top-level tree
// uses original draw IDs and includes shadow casters outside the camera.
class RayScene {
  public:
    struct Look {
        bool ready{}, mapped{}, full{};
        std::string_view reason{};
    };
    explicit RayScene(Context&);
    ~RayScene();
    Look prepare(const Geometry&, std::span<const render::Instance>, const RayInputs&,
                 std::span<const uint8_t> solidHosts, const Effects&);
    // Full transport reserves all immutable draw ranges before selecting its
    // profile. Every hit remains a candidate for per-pixel alpha testing.
    void reserveHits(const Geometry&);
    void prepareHits(std::span<const render::Instance>, std::span<const uint8_t> masks);
    void bind(VkDescriptorSet, unsigned binding = 3) const;
    // Record after deformation. A frame may build a batch of bottom-level
    // trees while shadow maps still draw. Publish only after submission.
    [[nodiscard]] bool pending() const noexcept;
    void encode(VkCommandBuffer) const;
    void submitted() noexcept;
    void edited() noexcept;
    [[nodiscard]] bool resting() const noexcept;
    [[nodiscard]] uint64_t bytes() const noexcept;
    [[nodiscard]] uint64_t triangles() const noexcept;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
