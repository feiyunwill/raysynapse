// SPDX-License-Identifier: MIT
#pragma once
#include <coroutine>
#include <exception>
#include <span>
#include <string_view>
#include <utility>

namespace hardware {
// A check that waits for the GPU gives the turn back with co_yield. A browser needs that turn to deliver results.
class Task {
  public:
    struct promise_type {
        std::exception_ptr error;
        Task get_return_object() { return Task(std::coroutine_handle<promise_type>::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(int) noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    Task() = default;
    explicit Task(std::coroutine_handle<promise_type> handle) : work(handle) {}
    Task(Task&& other) noexcept : work(std::exchange(other.work, {})) {}
    Task& operator=(Task&& other) noexcept {
        std::swap(work, other.work);
        return *this;
    }
    ~Task() {
        if (work) work.destroy();
    }
    explicit operator bool() const noexcept { return bool(work); }
    [[nodiscard]] bool step() {
        if (!work.done()) work.resume();
        if (auto error = work.promise().error) std::rethrow_exception(error);
        return work.done();
    }

  private:
    std::coroutine_handle<promise_type> work;
};

// The control run makes one deliberate mistake that the same check must refuse.
struct Mode {
    std::string_view name;
    Task (*run)(bool control);
};
[[nodiscard]] std::span<const Mode> deviceModes();
[[nodiscard]] std::span<const Mode> graphModes();
[[nodiscard]] Task begin(std::string_view name, bool control);
} // namespace hardware
