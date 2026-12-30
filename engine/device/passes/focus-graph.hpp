// SPDX-License-Identifier: MIT
#pragma once

#include "focus.hpp"
#include "../graph/plan.hpp"

namespace engine::gpu::passes::focus {

// The owner retains each object through completion. Use a generation that
// changes on replacement, even if a native address is reused. A dedicated
// resource omits allocation. Every resource sharing storage must supply its
// backing allocation, including buffers. Object IDs are unique per object type.
struct Binding {
    std::uint64_t object = 0;
    std::uint32_t generation = 0;
    std::uint64_t allocation = 0;
    bool operator==(const Binding&) const = default;
};

struct Bindings {
    rhi::Domain domain{};
    unsigned view = 0;
    glm::uvec2 size{};
    std::array<Binding, textureCount> images{};
    Binding constants{}; // Empty for inline root constants.

    Binding& operator[](Texture texture) { return images.at(unsigned(texture)); }
    const Binding& operator[](Texture texture) const { return images.at(unsigned(texture)); }
    bool operator==(const Bindings&) const = default;
};

[[nodiscard]] graph::Batch declare(const Bindings& bindings);

// One per view. The graph determines order when the binding layout is first
// prepared. Only the order is reusable. Dimensions and bound objects always
// come from the current recording. No native handle is owned by the schedule.
class Schedule {
  public:
    void prepare(const Bindings& bindings);
    void check(const Bindings& bindings) const;

    template<class Dispatch, class Composite>
    void record(const Bindings& current, Dispatch&& dispatch, Composite&& composite) const {
        check(current);
        for (auto index : order) {
            const auto& step = steps[index];
            if (step.composite())
                composite(step);
            else
                dispatch(step, groups(step, sizes));
        }
    }

  private:
    Bindings prepared{};
    detail::FocusSizes sizes{};
    std::array<unsigned, steps.size()> order{};
};

} // namespace engine::gpu::passes::focus
