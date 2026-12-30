// SPDX-License-Identifier: MIT
#pragma once

#include "focus.hpp"
#include "../graph/plan.hpp"
#include "../rhi/compute.hpp"

namespace engine::gpu::passes::focus {

// The owner retains each object through completion. Use a generation that
// changes on replacement, even if a native address is reused. A dedicated
// resource omits allocation. Every resource sharing storage must supply its
// backing allocation, including buffers. Object IDs are unique per object type.
struct Binding {
    std::uint64_t object = 0;
    std::uint32_t generation = 0;
    std::uint64_t allocation = 0;
    [[nodiscard]] std::uint64_t backing() const { return allocation ? allocation : object; }
    bool operator==(const Binding&) const = default;
};

struct Bindings {
    rhi::Domain domain{};
    unsigned view = 0;
    glm::uvec2 size{};
    std::array<Binding, textureCount> images{};
    Binding constants{}; // Empty for inline root constants.
    bool sampledPicture = false; // An overlay may enter and leave in shader-read layout.
    [[nodiscard]] Images external() const {
        return {(*this)[Texture::picture].backing(), (*this)[Texture::feedback].backing()};
    }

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

// Adopt the descriptors when they are actually populated. A cached table
// carries the exact views, sampler and constants that the native set names.
struct Table {
    std::uint64_t object = 0, layout = 0;
    unsigned generation = 0;
    std::array<Binding, samplerSlot + 1> slots{};
};
using Tables = std::array<const Table*, steps.size()>;
struct Programs {
    rhi::Domain domain{};
    std::uint64_t sampler = 0;
    struct Kernel {
        std::uint64_t pipeline = 0, layout = 0;
    };
    std::array<Kernel, programs.size()> kernels{};
    rhi::Groups maximum{};
};

// All current focus resources, layouts, pipelines and tables fit in this
// flight. The owner retires the lease with the native command submission.
using Lease = rhi::Lease<40>;
struct Composite {
    rhi::Import<rhi::Graphics> pipeline;
    rhi::DescriptorTable table;
};

class Recording {
  public:
    Recording(const Schedule&, const Bindings&, const Programs&, const Tables&, Images previous, Lease&);
    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;

    template<class Lower, class Draw>
    void encode(Lower lower, Draw draw) {
        lease.require(final.pipeline);
        rhi::visitBindings(final.table, [&](const auto& resource) { lease.require(resource); });
        compute.record(lease, lower);
        draw(final);
    }

  private:
    Lease& lease;
    std::array<std::array<rhi::Binding, samplerSlot + 1>, steps.size()> bindings;
    std::array<rhi::Dispatch, steps.size() - 1> commands;
    rhi::ComputeEncoder compute;
    Composite final{};
};

} // namespace engine::gpu::passes::focus
