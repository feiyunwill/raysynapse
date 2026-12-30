// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "weather-air.hpp"
#include "../transport.hpp"

namespace engine::gpu::passes::weather {
struct Camera;
}

namespace engine::gpu::vk {
class Pages;
struct Geometry;

// The shared air volume carries the fog, shelter map and weather of the
// current view. The camera, drops, glass and smoke all read the same table.
class WeatherPass {
  public:
    WeatherPass(Context&, const Config&, const Quality&, const Geometry&, VkRenderPass scenePass,
                VkPipelineLayout sceneLayout, const Buffer& frame, const Image& normals, const Pages*);
    ~WeatherPass();
    void replacePages(const Pages&);
    void prepare(unsigned slot, const detail::WeatherWork&, const Effects&, const Lighting&,
                 const detail::Constants&, const Geometry&, const Buffer& instances, const Buffer& lights,
                 VkDescriptorSet sceneSet, const Image& historyWrite, VkExtent2D viewport,
                 const SkyMedia& sky = {});
    [[nodiscard]] bool activeWeather() const noexcept;
    void encode(VkCommandBuffer, const Geometry&) const;
    void background(VkCommandBuffer, bool reversed) const;
    void drops(VkCommandBuffer, VkFramebuffer) const;
    void submitted() noexcept;
    void forget(unsigned slot) noexcept;
    [[nodiscard]] uint64_t memory() const noexcept;
    [[nodiscard]] const Buffer& volume() const;
    [[nodiscard]] const detail::AirTable& table() const;
    [[nodiscard]] const Buffer* shares() const;
    [[nodiscard]] const passes::weather::Camera& plan() const;
    [[nodiscard]] uint32_t bits() const;
    [[nodiscard]] VkRenderPass overlay() const;

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace engine::gpu::vk
