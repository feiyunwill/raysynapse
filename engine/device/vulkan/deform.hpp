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
    Program program, posed;
    Buffer rest, influences, palette, result, profiles;
    Pool pool;
    VkDescriptorSet set{};
    size_t vertices{}, joints{}, destination{}, stride{}, kept{};
    uint64_t seen{};
    bool planned{}, retained{}, holds{}, inScene{};
    struct Dispatch {
        render::SkinRun run;
        uint32_t stored{}, shift{};
    };
    std::vector<Dispatch> dispatches;
    std::vector<render::SkinRun> copies;
    std::vector<std::byte> packed;

    void reserve(Context&, size_t count);
    void writeWeights(size_t first, size_t count);

  public:
    Deform(Context&, const Config&, const Quality&, const render::Scene&, const detail::SkinUpload&,
           const Buffer* sceneOutput = nullptr);
    void prepare(Context&, const detail::SkinUpload&, const render::BendProfile&, const render::SkinNeed&,
                 const Effects&, bool reset, bool share, bool target);
    void encode(VkCommandBuffer, const Buffer& target) const;
    [[nodiscard]] bool active() const { return !dispatches.empty(); }
    [[nodiscard]] bool direct() const noexcept { return inScene; }
    [[nodiscard]] bool fits(const detail::SkinUpload& skin) const {
        return actors && vertices == actors->vertices() && joints == actors->joints() &&
               destination == skin.offset();
    }
    void committed();
    void edited() noexcept { history.invalidate(); }
    void resume(Deform& previous) noexcept {
        history = std::move(previous.history);
        history.invalidate();
    }
    uint64_t skinBytes() const;
};
} // namespace engine::gpu::vk
