// SPDX-License-Identifier: MIT
// A finite presentation check with the same model and camera as first-frame/planet.cpp.
#include "../model-viewer/orrery.hpp"
#include <engine/device/device.hpp>
#include <engine/render/renderer.hpp>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string_view>

#ifndef VULKAN_OFFSCREEN
#include <engine/device/vulkan/surface.hpp>
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_vulkan.h>
#endif

namespace {
namespace gpu = engine::gpu;
namespace render = engine::render;
namespace fs = std::filesystem;

#ifndef VULKAN_OFFSCREEN
VkSurfaceKHR create(VkInstance instance, void* window) {
    VkSurfaceKHR surface{};
    if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(window), instance, nullptr, &surface))
        throw std::runtime_error(SDL_GetError());
    return surface;
}
void destroy(VkInstance instance, VkSurfaceKHR surface) noexcept {
    SDL_Vulkan_DestroySurface(instance, surface, nullptr);
}

fs::path shaderDirectory() {
#ifdef __ANDROID__
    // SDL can open APK assets. The device reads regular files, so refresh its
    // private copy on every launch, in a folder distinct from the asset paths.
    const auto* files = SDL_GetAndroidInternalStoragePath();
    if (!files)
        throw std::runtime_error(SDL_GetError());
    const auto directory = fs::path(files) / "vulkan-frame";
    fs::create_directories(directory);
    for (const char* name : {"forward-vs.spv", "forward-ps.spv"}) {
        size_t bytes = 0;
        const auto asset = std::string("shaders/") + name;
        const std::unique_ptr<void, decltype(&SDL_free)> data(SDL_LoadFile(asset.c_str(), &bytes), SDL_free);
        if (!data || !SDL_SaveFile((directory / name).string().c_str(), data.get(), bytes))
            throw std::runtime_error(asset + " could not be staged. " + SDL_GetError());
    }
    return directory;
#else
    const auto* base = SDL_GetBasePath();
    if (!base)
        throw std::runtime_error(SDL_GetError());
    return fs::path(reinterpret_cast<const char8_t*>(base)) / "shaders";
#endif
}
#endif

void run(int argc, char** argv) {
    gpu::Config config{.width = 1280, .height = 720};
    int argument = 1;
#ifdef VULKAN_OFFSCREEN
    // Software Vulkan is an explicit offscreen diagnostic only.
    if (argument < argc && std::string_view(argv[argument]) == "--software") {
        config.softwareAdapter = true;
        ++argument;
    }
#endif
    unsigned frames = 120;
    if (argument < argc) {
        const std::string_view text(argv[argument++]);
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, frames);
        if (argc - argument > 1 || parsed.ec != std::errc{} || parsed.ptr != end || !frames || frames > 3600)
            throw std::invalid_argument("Use vulkan-frame [frames from 1 to 3600] [capture.png]");
    }
#ifdef VULKAN_OFFSCREEN
    config.shaderDirectory = fs::absolute(argv[0]).parent_path() / "shaders";
#else
    if (!SDL_Init(SDL_INIT_VIDEO))
        throw std::runtime_error(SDL_GetError());
    struct Quit { ~Quit() { SDL_Quit(); } } quit;
    const std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(
        SDL_CreateWindow("Pocket Cosmos", int(config.width), int(config.height), SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE),
        SDL_DestroyWindow);
    if (!window)
        throw std::runtime_error(SDL_GetError());
    Uint32 count = 0;
    const auto names = SDL_Vulkan_GetInstanceExtensions(&count);
    if (!names)
        throw std::runtime_error(SDL_GetError());
    const gpu::VulkanSurface surface{{names, count}, window.get(), create, destroy};
    config.vulkanSurface = &surface;
    config.shaderDirectory = shaderDirectory();
    bool paused = false;
#endif

    auto scene = model_viewer::orrery();
    render::Renderer<> renderer(scene);
    std::unique_ptr<gpu::Device> device; // Destroyed before the SDL window.
    for (unsigned drawn = 0; drawn < frames;) {
#ifndef VULKAN_OFFSCREEN
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
                return;
            if (event.type == SDL_EVENT_WILL_ENTER_BACKGROUND) {
                device.reset();
                paused = true;
            }
            if (event.type == SDL_EVENT_DID_ENTER_FOREGROUND)
                paused = false;
        }
        int width = 0, height = 0;
        if (!paused && !SDL_GetWindowSizeInPixels(window.get(), &width, &height))
            throw std::runtime_error(SDL_GetError());
        if (width <= 0 || height <= 0 || (SDL_GetWindowFlags(window.get()) & SDL_WINDOW_MINIMIZED)) {
            SDL_Delay(20);
            continue;
        }
        if (config.width != unsigned(width) || config.height != unsigned(height)) {
            config.width = unsigned(width);
            config.height = unsigned(height);
            if (device)
                device->resize(config.width, config.height);
        }
#endif
        if (!device) {
            device = std::make_unique<gpu::Device>(scene, config);
#ifdef VULKAN_OFFSCREEN
            std::printf("Vulkan %s %s\n", config.softwareAdapter ? "software diagnostic" : "adapter", device->adapter().c_str());
#else
            SDL_Log("Vulkan adapter %s on %s", device->adapter().c_str(), SDL_GetCurrentVideoDriver());
#endif
        }
        const float aspect = float(config.width) / float(config.height);
        const auto& packet = renderer.prepare({
            .camera = {{0, 0, 6}, {0, 0, -1}, glm::radians(60.f), aspect, .1f, 100.f},
            .width = config.width, .height = config.height});
        device->render(packet);
        ++drawn;
    }
    if (argument < argc)
        device->capture(argv[argument]);
}
} // namespace

int main(int argc, char** argv) try {
    run(argc, argv);
    return 0;
} catch (const std::exception& error) {
#ifdef VULKAN_OFFSCREEN
    std::fprintf(stderr, "Vulkan frame failed. %s\n", error.what());
#else
    SDL_Log("Vulkan frame failed. %s", error.what());
#endif
    return 1;
}
