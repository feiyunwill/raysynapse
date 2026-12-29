// SPDX-License-Identifier: MIT
#pragma once

#include <SDL3/SDL.h>
#include <android/thermal.h>

namespace cosmos {
// Keep minSdk 29. Only API 30 and newer export the native thermal manager.
class Thermal {
  public:
    Thermal() {
        if (SDL_GetAndroidSDKVersion() >= 30)
            library = SDL_LoadObject("libandroid.so");
        if (library) {
            const auto acquire = reinterpret_cast<AThermalManager* (*)()>(
                SDL_LoadFunction(library, "AThermal_acquireManager"));
            release = reinterpret_cast<void (*)(AThermalManager*)>(
                SDL_LoadFunction(library, "AThermal_releaseManager"));
            status = reinterpret_cast<AThermalStatus (*)(AThermalManager*)>(
                SDL_LoadFunction(library, "AThermal_getCurrentThermalStatus"));
            if (acquire && release && status)
                manager = acquire();
        }
        if (!manager)
            SDL_Log("Android thermal status unavailable. Using the selected quality.");
    }
    Thermal(const Thermal&) = delete;
    Thermal& operator=(const Thermal&) = delete;
    ~Thermal() {
        if (manager)
            release(manager);
        if (library)
            SDL_UnloadObject(library);
    }

    bool limited() {
        const auto now = SDL_GetTicks();
        if (!manager || now < nextPoll)
            return low;
        // A pause or a missed poll breaks the run of cool readings.
        if (now >= nextPoll + 1000)
            coolSince = 0;
        nextPoll = now + 1000;
        const auto severity = status(manager);
        if (severity >= ATHERMAL_STATUS_MODERATE)
            low = true;
        // A missing reading cannot demonstrate that the phone has cooled.
        if (low && severity == ATHERMAL_STATUS_NONE) {
            if (!coolSince)
                coolSince = now;
            if (now - coolSince >= 30'000)
                low = false;
        } else {
            coolSince = 0;
        }
        return low;
    }

  private:
    SDL_SharedObject* library{};
    AThermalManager* manager{};
    void (*release)(AThermalManager*){};
    AThermalStatus (*status)(AThermalManager*){};
    Uint64 nextPoll{}, coolSince{};
    bool low = false;
};
} // namespace cosmos
