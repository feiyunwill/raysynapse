// SPDX-License-Identifier: MIT
#pragma once
#include "../field.hpp"
#include "../graph/plan.hpp"
#include "../rhi/storage.hpp"
#include <memory>
#include <optional>
#include <span>

namespace engine::gpu::passes::field {
// Each policy preserves the existing source index after reset and the point
// where the snapshot is recorded relative to the fragment resolve.
enum class Policy { retainAfterResolve, resetBeforeResolve, implicitBeforeResolve };
struct Bindings {
    std::uint64_t inputs{};
    std::array<std::uint64_t, 2> states{};
    bool operator==(const Bindings&) const = default;
};

struct Step {
    unsigned node, source, target, groups;
    detail::FieldDispatch dispatch;
};
struct Compiled;
struct Plan {
    bool upload{}, clearInputs{}, clearStates{}, copyBeforeResolve{};
    unsigned buffers{}, start{}, result{};
    FieldCopy copy{};
    std::optional<unsigned> copySlot; // Physical binding for this submission only.
    std::span<const Step> steps; // Owned by this recording even if its cache entry is replaced.
    [[nodiscard]] const graph::Plan& compiled() const;

  private:
    friend class Schedule;
    std::shared_ptr<const Compiled> recording;
    rhi::Domain owner{};
    std::uint64_t serial{};
};

// One schedule per permanent native set. A new recording supersedes any
// unsubmitted plan. Acceptance advances the source, independently of polling.
class Schedule {
  public:
    [[nodiscard]] Plan prepare(FieldProgram, const FieldFrame&, Policy, Bindings,
                               std::optional<unsigned> copySlot = std::nullopt);
    void check(const Plan&, Bindings) const;
    void submitted(const Plan&) noexcept;
    [[nodiscard]] unsigned read() const noexcept { return source; }

  private:
    // One immutable recording per ping-pong phase. A graph only uses phase zero.
    std::array<std::shared_ptr<const Compiled>, 2> cache;
    rhi::Session session;
    std::uint64_t serial{};
    bool pending{}, initialized{};
    unsigned source{};
    Bindings objects{};
    FieldProgram program{};
    Policy policy{};
};
} // namespace engine::gpu::passes::field
