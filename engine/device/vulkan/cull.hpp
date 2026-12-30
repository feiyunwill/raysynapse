// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../passes/cull.hpp"

namespace engine::gpu::vk {
// The same conservative bounds, draw runs and firstInstance layout as WebGPU.
// The host keeps material order. The GPU only zeros invisible commands' instance counts.
class CullPass {
  public:
    CullPass(Context&, const std::filesystem::path& shaderDirectory, const render::Scene&,
             const Buffer& instances, std::span<const render::Draw> uploaded);
    // After waiting for the last submission, before starting the render pass.
    // Returns selected draw IDs, including all instances in merged indirect commands.
    [[nodiscard]] std::span<const unsigned> prepare(const render::FramePacket<>& packet,
                                                    unsigned firstSkinDraw, bool instanceRuns);
    void upload(const glm::mat4& viewProjection);
    void encode(VkCommandBuffer) const;
    [[nodiscard]] bool indirect() const { return active; }
    [[nodiscard]] const Buffer& argumentBuffer() const noexcept { return arguments; }
    [[nodiscard]] size_t commandCount() const noexcept { return selection.plan.commands.size(); }
    [[nodiscard]] const cull::Plan& selected() const noexcept { return selection.plan; }

  private:
    const render::Scene* scene;
    std::span<const render::Draw> draws;
    size_t capacity;
    Buffer params, bounds, commands, arguments;
    SetLayout bindings;
    Layout layout;
    Program program;
    Pool pool;
    VkDescriptorSet set{};
    passes::Cull selection;
    std::uint64_t revision = 0;
    VkDeviceSize written = 0;
    std::uint32_t groups = 0;
    bool active = false;
};
} // namespace engine::gpu::vk
