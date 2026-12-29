// SPDX-License-Identifier: MIT
// Exercise the real event callback without a window or a Vulkan runtime.
#include "lifecycle.hpp"
#include <cstdio>
#include <stdexcept>

int main() try {
    cosmos::Lifecycle state;
    const auto notify = [&](SDL_EventType type) {
        SDL_Event event{};
        event.type = type;
        cosmos::Lifecycle::watch(&state, &event);
    };
    const auto expect = [&](bool paused, bool release, bool stop = false) {
        const auto change = state.take();
        if (change.pause != paused || change.release != release || change.stop != stop ||
            state.current() != (!paused && !stop))
            throw std::runtime_error("Incorrect lifecycle transition");
    };
    notify(SDL_EVENT_MOUSE_MOTION);
    expect(false, false);
    notify(SDL_EVENT_WILL_ENTER_BACKGROUND);
    notify(SDL_EVENT_DID_ENTER_BACKGROUND);
    expect(true, true);
    notify(SDL_EVENT_WILL_ENTER_FOREGROUND);
    expect(true, false);
    notify(SDL_EVENT_DID_ENTER_FOREGROUND);
    expect(false, false);

    // SDL can block inside one poll from pause all the way through resume.
    notify(SDL_EVENT_WILL_ENTER_BACKGROUND);
    notify(SDL_EVENT_DID_ENTER_FOREGROUND);
    if (state.current())
        throw std::runtime_error("Stale surface was reused");
    expect(false, true);
    expect(false, false);
    if (!state.retrySurface() || state.retrySurface())
        throw std::runtime_error("Expected exactly one surface retry");
    state.submitted();
    if (!state.retrySurface())
        throw std::runtime_error("Successful frame did not restore retry");
    notify(SDL_EVENT_DID_ENTER_BACKGROUND);
    notify(SDL_EVENT_DID_ENTER_FOREGROUND);
    expect(false, true);
    if (!state.retrySurface())
        throw std::runtime_error("Fresh window did not restore retry");
    notify(SDL_EVENT_TERMINATING);
    notify(SDL_EVENT_DID_ENTER_FOREGROUND);
    expect(false, false, true);
    std::puts("Vulkan host lifecycle controls passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
