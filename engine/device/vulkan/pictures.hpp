// SPDX-License-Identifier: MIT
#pragma once
#include "graphics.hpp"
#include "../pictures.hpp"
#include <array>

namespace engine::gpu::vk {
// Shared by all raster profiles and scene replacements. Only the renderer
// writes a flight's transfer buffer, after waiting for that flight slot.
class Pictures {
  public:
    Pictures(Context&, std::span<const HostPicture>);
    void paint(unsigned, const PictureRect&, std::span<const uint8_t>, unsigned stride);
    [[nodiscard]] bool needsInit() const noexcept {
        for (const auto& e : entries)
            if (!e.initialized)
                return true;
        return false;
    }
    [[nodiscard]] bool pending() const noexcept {
        for (const auto& e : entries)
            if (!e.initialized || !e.changed.parts().empty())
                return true;
        return false;
    }
    [[nodiscard]] uint64_t pendingBytes(unsigned flight) const;
    [[nodiscard]] uint64_t extraBytes() const noexcept;
    void releaseExtra() noexcept;
    void reserve(Context&, unsigned flight);
    void upload(Context&, VkCommandBuffer, unsigned flight = 0);
    void submitted();
    SetLayout layout;
    VkDescriptorSet set{};

  private:
    struct Entry {
        Image image;
        unsigned bytes{};
        std::vector<uint8_t> pixels;
        detail::PaintedParts changed;
        std::array<Buffer, Context::maxFlights> transfer;
        bool initialized = false;
    };
    std::vector<Entry> entries;
    Pool pool;
};
} // namespace engine::gpu::vk
