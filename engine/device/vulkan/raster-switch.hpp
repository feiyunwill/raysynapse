// SPDX-License-Identifier: MIT
#pragma once
#include "context.hpp"
#include "surface.hpp"
#include "../lost-device.hpp"
#include "../passes/temporal.hpp"
#include <new>

namespace engine::gpu::vk {
// One try to replace the passes of a raster profile. For an upscaling view a refusal is an answer. Any other view, a
// lost device and a lost surface throw.
template <class Replace>
bool replaceRaster(passes::temporal::SampleSwitch& memory, upscaling::View* view, Replace&& replace) {
    if (!view) {
        replace();
        return true;
    }
    if (!memory.rests()) {
        try {
            replace();
            memory.done();
            return true;
        } catch (const DeviceLost&) {
            throw;
        } catch (const VulkanSurfaceLost&) {
            throw;
        } catch (const OutOfMemory& e) {
            memory.refuse(UpscaleReason::memoryRefused, e.what());
        } catch (const std::bad_alloc&) {
            memory.refuse(UpscaleReason::memoryRefused, "Unable to allocate the requested Vulkan raster profile");
        } catch (const std::runtime_error& e) {
            memory.refuse(UpscaleReason::evaluationFailed, e.what());
        }
    }
    memory.report(view->state);
    return false;
}
} // namespace engine::gpu::vk
