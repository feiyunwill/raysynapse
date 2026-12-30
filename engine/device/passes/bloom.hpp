// SPDX-License-Identifier: MIT
#pragma once

#include "../output.hpp"
#include "../rhi/types.hpp"
#include <array>
#include <span>

namespace engine::gpu::passes::output {

// A step produces one complete image. Reads refer to previous steps, or to
// the incoming linear picture. The last result is the sum at half size.
class Bloom {
  public:
    static constexpr unsigned levels = 6, capacity = 2 * levels - 1;
    static constexpr unsigned picture = UINT32_MAX;
    struct Step {
        unsigned index, source, detail;
        rhi::Extent from, to;
        [[nodiscard]] bool up() const { return source != detail; }
        [[nodiscard]] rhi::Extent groups() const { return {(to.width + 7) / 8, (to.height + 7) / 8}; }
        [[nodiscard]] std::array<float, 8> constants() const {
            const float w = float(from.width), h = float(from.height);
            const float a = float(to.width), b = float(to.height);
            return {w, h, 1.f / w, 1.f / h, a, b, 1.f / a, 1.f / b};
        }
    };

    Bloom() = default;
    explicit Bloom(rhi::Extent view) {
        if (!view.width || !view.height || view.width > 16u * 65535 || view.height > 16u * 65535)
            throw std::invalid_argument("Invalid bloom extent");
        const auto count = detail::bloomLevels(view.width, view.height);
        if (!count || count > levels)
            throw std::logic_error("Bloom levels exceed the descriptor budget");
        auto add = [&](unsigned fine, rhi::Extent to) {
            work[size] = {size, size ? size - 1 : picture, fine, view, to};
            view = to;
            ++size;
        };
        for (unsigned i = 0; i < count; ++i)
            add(i ? i - 1 : picture, {(view.width + 1) / 2, (view.height + 1) / 2});
        for (unsigned i = count - 1; i > 0; --i)
            add(i - 1, work[i - 1].to);
    }
    [[nodiscard]] std::span<const Step> steps() const { return {work.data(), size}; }
    [[nodiscard]] bool matches(unsigned width, unsigned height) const {
        return size && work[0].from == rhi::Extent{width, height};
    }

  private:
    std::array<Step, capacity> work{};
    unsigned size = 0;
};

} // namespace engine::gpu::passes::output
