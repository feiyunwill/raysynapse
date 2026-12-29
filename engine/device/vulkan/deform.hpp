// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "../transport.hpp"
#include "../../render/skinning.hpp"

namespace engine::gpu::vk {
// A single deformation tail is shared by the camera, its targets and all
// shadow passes. Prepare mapped data only after the previous submission.
class Deform {
    const render::Skinning* actors;
    render::SkinHistory history;
    SetLayout bindings;
    Layout layout;
    Program program;
    Buffer rest, influences, palette, result, profiles;
    Pool pool;
    VkDescriptorSet set{};
    size_t vertices{}, destination{}, stride{};
    uint64_t seen{};
    bool planned = false;
    std::vector<render::SkinRun> dispatches;
    std::vector<std::byte> packed;

    void reserve(Context&, size_t count);

  public:
    Deform(Context&, const Config&, const Quality&, const render::Scene&, const detail::SkinUpload&);
    void prepare(Context&, const detail::SkinUpload&, const render::BendProfile&, const render::SkinNeed&,
                 const Effects&, bool reset, bool share);
    void encode(VkCommandBuffer, const Buffer& target) const;
    [[nodiscard]] bool active() const { return !dispatches.empty(); }
    void committed();
    void resume(Deform& previous) noexcept {
        history = std::move(previous.history);
        history.invalidate();
    }
    uint64_t skinBytes() const;
};
} // namespace engine::gpu::vk
