// SPDX-License-Identifier: MIT
#pragma once

#include "storage.hpp"
#include <cstddef>

namespace engine::gpu::rhi {

struct Ticket {
    Domain domain;
    std::uint64_t serial = 0;
    bool operator==(const Ticket&) const = default;
};

enum class QueueState { idle, preparing, recorded, submitted, uncertain };

// Owned by a native in-flight slot, never by a single view. Queue tickets refer
// to this device's ordered graphics queue. Neither a view's return value nor a
// surface's presentation result proves the GPU has released anything.
class Flight final {
  public:
    Flight() = default;
    Flight(const Flight&) = delete;
    Flight& operator=(const Flight&) = delete;

    [[nodiscard]] QueueState state() const noexcept { return phase; }
    [[nodiscard]] Ticket ticket() const noexcept { return active; }

    void begin(const Session& owner, std::size_t count) {
        if (phase != QueueState::idle || !owner.accepts(owner.domain()))
            throw std::logic_error("Cannot begin an occupied or lost flight");
        pins.reserve(count);
        budget = count;
        active = {owner.domain(), 0};
        phase = QueueState::preparing;
    }

    template<class Ref, class Native>
    [[nodiscard]] const Native& retain(const Storage<Ref, Native>& storage, Ref ref) {
        if (phase != QueueState::preparing || pins.size() >= budget)
            throw std::logic_error("Reserve all references before recording");
        if (ref.id.domain != active.domain)
            throw std::invalid_argument("Resource belongs to another submission domain");
        auto pin = storage.get(ref);
        auto& object = *pin;
        pinResolved(pin);
        return object;
    }

    // The adapter must hold the prepared objects from this point until
    // abandonment or a native completion signal. A queue-side upload is its
    // own accepted batch if it can succeed independently of later work.
    void seal(const Session& owner, std::uint64_t serial) {
        if (phase != QueueState::preparing || !owner.accepts(active.domain) || !serial ||
            (last.domain == active.domain && serial <= last.serial))
            throw std::logic_error("Invalid recording or non-increasing completion ticket");
        active.serial = serial;
        phase = QueueState::recorded;
    }

    // Call before the first queue-visible operation. An error after this point
    // must leave the entire batch pinned unless native rejection is certain.
    void submitting() {
        if (phase != QueueState::recorded) throw std::logic_error("Unsealed recording");
        last = active;
        phase = QueueState::uncertain;
    }

    void signalled() noexcept {
        if (phase == QueueState::uncertain) phase = QueueState::submitted;
    }

    void quarantine() noexcept {
        if (phase == QueueState::submitted) phase = QueueState::uncertain;
    }

    [[nodiscard]] bool complete(Ticket completed) noexcept {
        if (phase != QueueState::submitted || completed.domain != active.domain ||
            completed.serial < active.serial)
            return false;
        clear();
        return true;
    }

    [[nodiscard]] bool abandon() noexcept {
        if (phase != QueueState::preparing && phase != QueueState::recorded) return false;
        clear();
        return true;
    }

    // Called only after the native queue has been drained or torn down.
    // Invalidation alone is not permission to release an uncertain batch.
    void queueDestroyed(Domain destroyed) noexcept {
        if (destroyed == active.domain) clear();
    }

  private:
    // Only Device can supply objects resolved by its own live storage tables.
    // Test the whole binding set before retaining anything. Capacity was
    // reserved at begin, and these shared ownership conversions cannot throw.
    friend class Device;
    template<class... T>
    void pinResolved(const std::shared_ptr<const T>&... refs) {
        if (phase != QueueState::preparing || sizeof...(T) > budget - pins.size())
            throw std::logic_error("Reserve all references before recording");
        (pins.emplace_back(refs), ...);
    }

    void clear() noexcept {
        pins.clear();
        active = {};
        phase = QueueState::idle;
    }
    std::vector<std::shared_ptr<const void>> pins;
    std::size_t budget = 0;
    Ticket active{}, last{};
    QueueState phase = QueueState::idle;
};

} // namespace engine::gpu::rhi
