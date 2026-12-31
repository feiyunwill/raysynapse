// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../transport.hpp"

namespace engine::gpu::passes::volume {
class Pending;
}
namespace engine::gpu::vk {
class Pages;

struct VolumeWork {
    detail::VolumePlan* plan{};
    std::span<const render::lights::Light> lamps;
    const render::Scene* scene{};
};

// Each simulation occupies a stable slot. All cameras see the latest cells,
// but compute their own light, depth layer and screen-space projection.
class VolumePass {
  public:
    VolumePass(Context&, const Config&, const Quality&, const Pages*,
               std::span<const Buffer, Context::maxFlights> frames, const Image& normals);
    ~VolumePass();
    void replacePages(const Pages&);
    void prepare(const VolumeWork&, const detail::Constants&, const render::Perspective&, const Lighting&,
                 const Effects&, VkExtent2D, const Image& color, const Image& depth, const Buffer& lights,
                 const Buffer& air, bool fogged, const Buffer* cloudShadow = nullptr,
                 const Buffer* skyShares = nullptr, unsigned flight = 0);
    [[nodiscard]] bool active() const noexcept;
    [[nodiscard]] bool advancing() const noexcept;
    [[nodiscard]] const detail::VolumeFrame& frame() const noexcept;
    [[nodiscard]] uint64_t bytes() const noexcept;
    [[nodiscard]] uint64_t extraBytes() const noexcept;
    // `pending` takes the steps and hands them on once the queue accepts this list.
    void step(VkCommandBuffer, detail::VolumePlan&, passes::volume::Pending& pending);
    void shine(VkCommandBuffer) const;
    void draw(VkCommandBuffer, size_t begin, size_t end);
    void depthChanged() noexcept;
    void submitted(uint64_t serial = 0) noexcept;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
