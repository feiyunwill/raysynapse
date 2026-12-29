// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "../pictures.hpp"

namespace engine::gpu::vk {
// Shared by all raster profiles and scene replacements. Only the renderer
// writes the transfer buffer, after waiting for the preceding submission.
class Pictures {
  public:
    Pictures(Context&, std::span<const HostPicture>);
    void paint(unsigned, const PictureRect&, std::span<const uint8_t>, unsigned stride);
    void upload(Context&, VkCommandBuffer);
    void submitted();
    SetLayout layout;
    VkDescriptorSet set{};

  private:
    struct Entry {
        Image image;
        unsigned bytes{};
        std::vector<uint8_t> pixels;
        detail::PaintedParts changed;
        Buffer transfer;
        bool initialized = false;
    };
    std::vector<Entry> entries;
    Pool pool;
};
} // namespace engine::gpu::vk
