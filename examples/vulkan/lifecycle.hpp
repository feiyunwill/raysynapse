// SPDX-License-Identifier: MIT
#pragma once

#include <SDL3/SDL_events.h>
#include <atomic>
#include <utility>

namespace cosmos {
// An SDL watch may run on another thread. Never touch the renderer, window or
// input state here. A pause and resume can both arrive during one SDL_PollEvent.
class Lifecycle {
  public:
    static bool SDLCALL watch(void* data, SDL_Event* event) noexcept {
        auto& pending = static_cast<Lifecycle*>(data)->flags;
        switch (event->type) {
        case SDL_EVENT_WILL_ENTER_BACKGROUND:
        case SDL_EVENT_DID_ENTER_BACKGROUND:
            pending.fetch_or(paused | stale);
            break;
        case SDL_EVENT_DID_ENTER_FOREGROUND:
            pending.fetch_and(~paused); // Keep the stale surface until the render thread retires it.
            break;
        case SDL_EVENT_TERMINATING:
            pending.fetch_or(stopped);
            break;
        }
        return true;
    }

    struct Change {
        bool stop, pause, release;
    };
    // Called only on the render thread.
    Change take() noexcept {
        const auto seen = flags.fetch_and(~stale);
        if (seen & stale)
            retrying = false;
        return {bool(seen & stopped), bool(seen & paused), bool(seen & stale)};
    }
    bool current() const noexcept { return !flags.load(); }
    bool retrySurface() noexcept { return !std::exchange(retrying, true); }
    void submitted() noexcept { retrying = false; }

  private:
    static constexpr unsigned paused = 1, stale = 2, stopped = 4;
    std::atomic_uint flags{};
    bool retrying{};
};
} // namespace cosmos
