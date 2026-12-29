#pragma once

// Per-slot hazard tracking for D3D12 HUD scene texture SRVs (1-descriptor table).

#include "../hud.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::gpu::d3d12::hud_slots {

struct BatchSlot {
    uint32_t descriptor = 0;
    bool sceneTexture = false;
};

[[nodiscard]] inline BatchSlot batchSlot(uint32_t key, uint32_t textureCount) {
    if (textureCount > UINT32_MAX - 2u - static_cast<uint32_t>(maxTargets))
        throw std::out_of_range("HUD texture count");
    if (key == HudQuad::none)
        return {0u, false};
    if (key == HudQuad::glyphs)
        return {1u + textureCount + static_cast<uint32_t>(maxTargets), false};
    if ((key & HudQuad::feed) != 0u) {
        const uint32_t feed = key & ~HudQuad::feed;
        if (feed >= maxTargets)
            throw std::out_of_range("HUD feed slot");
        return {1u + textureCount + feed, false};
    }
    if (key >= textureCount)
        throw std::out_of_range("HUD texture slot");
    return {1u + key, true};
}

class HazardTracker {
  public:
    HazardTracker() = default;
    explicit HazardTracker(uint32_t slots)
        : count_(slots), words_(static_cast<size_t>(slots) / 64u + static_cast<size_t>(slots % 64u != 0u), 0u) {}
    HazardTracker(const HazardTracker&) = default;
    HazardTracker& operator=(const HazardTracker&) = default;
    HazardTracker(HazardTracker&& o) noexcept
        : count_(std::exchange(o.count_, 0u)), words_(std::move(o.words_)), dirty_(std::exchange(o.dirty_, false)) {}
    HazardTracker& operator=(HazardTracker&& o) noexcept {
        if (this != &o) {
            count_ = std::exchange(o.count_, 0u);
            words_ = std::move(o.words_);
            dirty_ = std::exchange(o.dirty_, false);
        }
        return *this;
    }

    [[nodiscard]] uint32_t size() const noexcept { return count_; }
    [[nodiscard]] bool any() const noexcept { return dirty_; }
    void mark(uint32_t slot) noexcept {
        if (slot < count_) {
            words_[static_cast<size_t>(slot) / 64u] |= uint64_t{1} << (slot % 64u);
            dirty_ = true;
        }
    }
    [[nodiscard]] bool used(uint32_t slot) const noexcept {
        return dirty_ && slot < count_ &&
               (words_[static_cast<size_t>(slot) / 64u] & (uint64_t{1} << (slot % 64u))) != 0u;
    }
    template <class Drain> bool drainIfUsed(std::span<const uint32_t> ids, Drain&& drain) {
        if (!dirty_ || std::ranges::none_of(ids, [&](uint32_t id) { return used(id); }))
            return false;
        drain();
        std::ranges::fill(words_, uint64_t{0});
        dirty_ = false;
        return true;
    }

  private:
    uint32_t count_ = 0;
    std::vector<uint64_t> words_;
    bool dirty_ = false;
};

} // namespace engine::gpu::d3d12::hud_slots
