// SPDX-License-Identifier: MIT
// Vulkan only talks to a RenderDoc already injected by the host. This file
// never launches a capture tool, loads an SDK or tries to initialize PIX.
#include "../capture-tool.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace engine::gpu {
namespace {
namespace fs = std::filesystem;

// Same RenderDoc 1.1.2 ABI used by d3d12/capture-tool.cpp. Only the table
// prefix through TriggerMultiFrameCapture is needed.
struct RenderDoc {
    std::array<void*, 11> unused;
    void (*setFile)(const char*);
    const char* (*file)();
    uint32_t (*count)();
    uint32_t (*get)(uint32_t, char*, uint32_t*, uint64_t*);
    std::array<void*, 4> more;
    void (*begin)(void*, void*);
    uint32_t (*running)();
    uint32_t (*end)(void*, void*);
    void (*next)(uint32_t);
};

const RenderDoc* tool() noexcept {
    using Open = int (*)(int, void**);
    constexpr auto name = "RENDERDOC_GetAPI";
#ifdef _WIN32
    const auto library = GetModuleHandleW(L"renderdoc.dll");
    const auto open = library ? std::bit_cast<Open>(GetProcAddress(library, name)) : nullptr;
#else
    auto open = std::bit_cast<Open>(dlsym(RTLD_DEFAULT, name));
#ifdef RTLD_NOLOAD
    // A loader can keep the injected layer's symbols local. NOLOAD acquires
    // a reference only to a module that is already in this process.
    if (!open) {
        for (auto object : {"librenderdoc.so", "libVkLayer_GLES_RenderDoc.so"}) {
            if (auto* library = dlopen(object, RTLD_NOLOAD | RTLD_NOW)) {
                open = std::bit_cast<Open>(dlsym(library, name));
                dlclose(library);
                if (open)
                    break;
            }
        }
    }
#endif
#endif
    void* functions = nullptr;
    if (!open || open(10102, &functions) != 1)
        return nullptr;
    return static_cast<const RenderDoc*>(functions);
}

CaptureAnswer unavailable() {
    return {.text = "No Vulkan capture session. Start the application from RenderDoc and try again"};
}

std::string plain(fs::path file) {
    auto utf8 = file.replace_extension().u8string();
    return {utf8.begin(), utf8.end()};
}

fs::path target(const fs::path& asked, const RenderDoc& api) {
    if (asked.empty())
        throw std::invalid_argument("A capture needs the name of a file");
    if (api.running())
        throw std::logic_error("A RenderDoc capture is already in progress");
    auto file = fs::absolute(asked).lexically_normal();
    file.replace_extension(".rdc");
    fs::create_directories(file.parent_path());
    api.setFile(plain(file).c_str());
    return file;
}

std::mutex guard;
fs::path opened;
} // namespace

CaptureTool captureTool() noexcept {
    return tool() ? CaptureTool::renderDoc : CaptureTool::none;
}
CaptureTool prepareCapture() {
    return captureTool();
}

CaptureAnswer captureFrames(const fs::path& asked, unsigned frames) {
    if (!frames || frames > 100)
        throw std::invalid_argument("captureFrames records 1 to 100 frames");
    const std::lock_guard lock(guard);
    const auto* api = tool();
    if (!api)
        return unavailable();
    const auto file = target(asked, *api);
    api->next(frames);
    const auto what = frames == 1 ? "the next frame" : "the next " + std::to_string(frames) + " frames";
    return {CaptureTool::renderDoc, "RenderDoc records " + what + " to " + plain(file) + "_frame*.rdc", file};
}

CaptureAnswer beginCapture(const fs::path& asked) {
    const std::lock_guard lock(guard);
    if (!opened.empty())
        throw std::logic_error("beginCapture came twice without endCapture");
    const auto* api = tool();
    if (!api)
        return unavailable();
    auto file = target(asked, *api);
    api->begin(nullptr, nullptr);
    if (!api->running())
        throw std::runtime_error("RenderDoc could not begin a Vulkan capture. Check the RenderDoc log");
    opened = std::move(file);
    return {CaptureTool::renderDoc, "RenderDoc records", opened};
}

CaptureAnswer endCapture() {
    const std::lock_guard lock(guard);
    const auto* api = tool();
    const auto file = std::exchange(opened, {});
    if (!api)
        return unavailable();
    if (file.empty())
        throw std::logic_error("endCapture came without beginCapture");
    const auto count = api->count();
    if (!api->end(nullptr, nullptr))
        throw std::runtime_error("RenderDoc could not record. Check the RenderDoc log");
    const auto after = api->count();
    uint32_t length = 0;
    if (after > count && api->get(after - 1, nullptr, &length, nullptr) && length && length <= 65536) {
        std::string name(length, '\0');
        if (api->get(after - 1, name.data(), &length, nullptr)) {
            while (!name.empty() && !name.back())
                name.pop_back();
            if (!name.empty())
                return {CaptureTool::renderDoc, "RenderDoc recorded to " + name,
                        fs::path(std::u8string(name.begin(), name.end()))};
        }
    }
    return {CaptureTool::renderDoc, "RenderDoc recorded to " + plain(file) + "*.rdc", file};
}
} // namespace engine::gpu
