// SPDX-License-Identifier: MIT
#pragma once

#include "graphics.hpp"
#include "../transport.hpp"
#include <map>
#include <tuple>

namespace engine::gpu::vk {
// Six textures fit beside the camera and material groups even with shadow
// pages. Choose the shader variant for the whole scene at each edit.
class LobeMaps {
  public:
    LobeMaps(Context&, const render::Scene&, const TextureSet&, const Config&,
             const LobeMaps* previous = nullptr);
    SetLayout layout;
    std::vector<VkDescriptorSet> sets;
    bool packed = true, coatMapsLimited = false;

  private:
    struct Pair {
        VkImageView first{}, second{};
        std::shared_ptr<const Image> image;
    };
    std::map<std::tuple<bool, int, int>, Pair> pairs;
    Pool pool;
};

// Sample the solid scene without binding its attachments for both reading
// and writing. A glass draw can also borrow the next resolve's motion image.
class SceneCopy {
  public:
    SceneCopy(Context&, const Config&, const Quality&, const Buffer& frame,
              VkDescriptorSetLayout sceneBindings, VkDescriptorSet scene, std::span<const Slot> sceneSlots,
              bool behind);
    [[nodiscard]] uint64_t bytes(VkExtent2D extent) const noexcept;

    class Camera {
      public:
        Camera(Context&, const SceneCopy&, const Image& color, const Image& motion, const Image& depth,
               const std::array<Image, 2>& history);
        void prepare(const SceneCopy&, VkExtent2D viewport, unsigned write, bool reflecting,
                     const Buffer& frame, VkDescriptorSet sceneSet);
        void encode(const SceneCopy&, VkCommandBuffer) const;
        [[nodiscard]] VkDescriptorSet set(bool glass, bool behind) const;
        [[nodiscard]] const Image& snapshot() const { return opaque; }
        [[nodiscard]] const Image& distances() const { return distance; }

      private:
        struct Level {
            View view;
            Framebuffer frame;
            VkDescriptorSet set{};
            VkExtent2D extent{};
        };
        Image opaque, distance;
        Buffer limits;
        std::vector<Level> levels;
        std::array<Framebuffer, 2> frames;
        std::array<VkImageView, 2> travel{};
        Framebuffer measured;
        Pool pool;
        VkDescriptorSet measure{};
        std::array<VkDescriptorSet, 4> sceneSets{};
        std::vector<VkCopyDescriptorSet> copies;
        VkDeviceSize stride = 0;
        unsigned index = 0;
        bool paired = false;
    };

  private:
    VkDevice device;
    const Buffer& constants;
    VkDescriptorSetLayout bindings;
    VkDescriptorSet source;
    std::vector<Slot> slots;
    Pass single, dual, nearPass;
    SetLayout copyBindings, mipBindings, depthBindings;
    Layout copyLayout, mipLayout, depthLayout;
    Program copy, pair, mip, depth;
};
} // namespace engine::gpu::vk
