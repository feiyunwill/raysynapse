// SPDX-License-Identifier: MIT
// Runs one image profile of vulkan/*-tests.cpp in a page. A native program saves a picture that waits for the
// graphics card. Here the page saves its canvas, then waits for the card and for the browser's callbacks.
#include "../../pipeline.hpp"
#include <cerrno>
#include <cstring>
#include <ctime>
#include <emscripten.h>
#include <stdexcept>

#define PROFILE(name, entry) int entry(int, char**);
#include "profiles.inc"
#undef PROFILE

namespace {
// False when the canvas shows no picture, as after a change of its size.
EM_ASYNC_JS(int, saveCanvas, (const char* path), {
    const name = UTF8ToString(path);
    const bytes = await Module['canvas'].save(name);
    if (!bytes) return 0;
    FS.writeFile(name, bytes);
    return 1;
});
EM_ASYNC_JS(void, settle, (double milliseconds), { await Module['canvas'].settle(milliseconds); });

void save(const std::filesystem::path& path) {
    if (!saveCanvas(path.c_str()))
        throw std::logic_error("The canvas shows no picture to save");
    settle(0);
}
} // namespace

namespace engine::gpu {
void Pipeline::capture(const std::filesystem::path& path) const {
    save(path);
}
void Device::capture(const std::filesystem::path& path) const {
    save(path);
}
} // namespace engine::gpu

// std::this_thread::sleep_for would keep the page busy. Programs that compile meanwhile arrive between tasks.
extern "C" int nanosleep(const timespec* time, timespec* left) {
    settle(double(time->tv_sec) * 1000 + double(time->tv_nsec) / 1e6);
    if (left)
        *left = {};
    return 0;
}

extern "C" EMSCRIPTEN_KEEPALIVE int engine_web_profile(const char* profile, const char* option) {
    char program[] = "profile", shaders[] = "/shaders", output[] = "/output";
    std::string last = option;
    char* arguments[] = {program, shaders, output, last.data(), nullptr};
    int (*entry)(int, char**) = nullptr;
#define PROFILE(name, function)                                                                              \
    if (!std::strcmp(profile, name))                                                                         \
        entry = function;
#include "profiles.inc"
#undef PROFILE
    if (!entry) {
        std::fprintf(stderr, "No profile named %s in this page\n", profile);
        return 2;
    }
    const int result = entry(last.empty() ? 3 : 4, arguments);
    std::fflush(nullptr);
    return result;
}
