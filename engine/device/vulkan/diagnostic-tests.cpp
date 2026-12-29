// SPDX-License-Identifier: MIT
// No Vulkan instance or real capture session is created.
#include "diagnostics.hpp"
#include "../capture-tool.hpp"
#include "../lost-device.hpp"
#include <bit>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {
namespace gpu = engine::gpu;
using gpu::vk::Diagnostics;

void require(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}

VkExtensionProperties extension(const char* name) {
    VkExtensionProperties result{};
    std::snprintf(result.extensionName, sizeof(result.extensionName), "%s", name);
    return result;
}

void messages() {
    engine::render::Log log;
    log.pass([](const auto&) {});
    log.start();
    Diagnostics routes;
    std::vector<const char*> names{VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
    const std::array offered{extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)};
    VkInstanceCreateInfo info{};
    routes.configure(true, false, offered, names, info);
    require(names.size() == 1 && info.enabledLayerCount == 1 &&
                std::string_view(*info.ppEnabledLayerNames) == Diagnostics::validation,
            "Missing layer or repeated debug extension");
    const auto* hook = static_cast<const VkDebugUtilsMessengerCreateInfoEXT*>(info.pNext);
    require(hook && hook->pfnUserCallback && hook->pUserData, "Validation has no callback");
    const auto send = [&](auto severity, const char* message) {
        VkDebugUtilsMessengerCallbackDataEXT event{};
        event.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT;
        event.pMessage = message;
        require(hook->pfnUserCallback(severity, VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT, &event,
                                      hook->pUserData) == VK_FALSE,
                "Validation callback tried to abort a Vulkan call");
    };
    send(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT, "a warning");
    routes.inspect();
    send(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT, "first fault");
    send(VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT, "second fault");
    const auto lines = log.last();
    require(lines.size() == 3 && lines[0].level == engine::render::LogLevel::warning &&
                lines[1].level == engine::render::LogLevel::error && lines[1].topic == "Vulkan" &&
                lines[2].text == "second fault",
            "Validation messages did not reach render::Log");
    bool raised = false;
    try {
        routes.inspect();
    } catch (const std::runtime_error& e) {
        raised = std::string_view(e.what()).find("first fault") != std::string_view::npos;
    }
    require(raised, "First validation error did not reach the caller");
    routes.inspect();
}

void features() {
    std::vector<const char*> names;
    VkInstanceCreateInfo info{};
    const auto debug = extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    bool refused = false;
    try {
        Diagnostics without;
        without.configure(false, true, {&debug, 1}, names, info);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused, "Silently disabled requested shader instrumentation");
#ifdef VK_EXT_validation_features
    Diagnostics with;
    const std::array all{debug, extension(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)};
    with.configure(false, true, all, names, info);
    const auto* settings = static_cast<const VkValidationFeaturesEXT*>(info.pNext);
    require(names.size() == 2 && info.enabledLayerCount == 1 && settings && settings->pNext &&
                settings->sType == VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT &&
                settings->enabledValidationFeatureCount == 2 &&
                settings->pEnabledValidationFeatures[0] == VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT &&
                settings->pEnabledValidationFeatures[1] ==
                    VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT,
            "Shader validation options or debug routing are missing");
#endif
}

std::string_view lastMarker;
VKAPI_ATTR void VKAPI_CALL recordLabel(VkCommandBuffer, const VkDebugUtilsLabelEXT* info) {
    if (info->sType == VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT)
        lastMarker = info->pLabelName;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL lookup(VkInstance, const char* name) {
    return std::string_view(name) == "vkCmdInsertDebugUtilsLabelEXT"
               ? std::bit_cast<PFN_vkVoidFunction>(&recordLabel)
               : nullptr;
}

void markers() {
    Diagnostics routes;
    std::vector<const char*> names;
    const auto debug = extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    VkInstanceCreateInfo info{};
    routes.configure(false, false, {&debug, 1}, names, info);
    require(!info.enabledLayerCount && !info.pNext && names.size() == 1, "Labels enabled validation");
    routes.open(VK_NULL_HANDLE, lookup);
    routes.begin();
    routes.pass(VK_NULL_HANDLE, "abandoned");
    routes.begin();
    routes.pass(VK_NULL_HANDLE, "Depth");
    routes.pass(VK_NULL_HANDLE, "Resolve");
    require(lastMarker == "Resolve", "Missing Vulkan debug label");
    routes.submitted();
    routes.begin();
    routes.submitted(); // An upload or readback.
    gpu::LostDevice loss;
    routes.describe(loss);
    require(!loss.located && loss.waiting == std::vector<std::string>{"Depth", "Resolve"},
            "Unsubmitted passes or false GPU progress in the device loss report");
    routes.begin();
    for (unsigned i = 0; i < 300; ++i)
        routes.pass(VK_NULL_HANDLE, "Opaque");
    routes.submitted();
    routes.describe(loss);
    require(loss.waiting.size() == 256 && loss.waiting.front() == "Opaque", "Unbounded pass list");
    routes.close(VK_NULL_HANDLE);
}

void capture() {
    for (unsigned count : {0u, 101u}) {
        try {
            (void)gpu::captureFrames("invalid", count);
            throw std::runtime_error("Accepted invalid frame count");
        } catch (const std::invalid_argument&) {
        }
    }
    const auto tool = gpu::prepareCapture();
    require(tool == gpu::captureTool() && tool != gpu::CaptureTool::pix, "Wrong Vulkan capture tool");
    if (tool == gpu::CaptureTool::none)
        for (const auto& result : {gpu::captureFrames({}), gpu::beginCapture({}), gpu::endCapture()})
            require(!result && result.file.empty() && result.text.find("RenderDoc") != std::string::npos,
                    "No Vulkan capture session needs actionable guidance");
}
} // namespace

int main() try {
    messages();
    features();
    markers();
    capture();
    std::puts("Vulkan diagnostic controls passed without a graphics device");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Vulkan diagnostic controls failed. %s\n", e.what());
    return 1;
}
