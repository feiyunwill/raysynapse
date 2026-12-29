// SPDX-License-Identifier: MIT
#pragma once
#include "context.hpp"
#include "surface.hpp"
#include "../lost-device.hpp"
#include "../upscaling/view.hpp"
#include <new>

namespace engine::gpu::vk {
// Keep a failed optional replacement from recompiling an entire raster
// profile every frame. Changing the requested mode or output allows a retry.
class RasterSwitch {
    upscaling::Extent output{};
    unsigned edits = 0;
    UpscaleReason reason = UpscaleReason::none;
    std::string detail;

  public:
    template <class Replace> bool attempt(upscaling::View* view, upscaling::Extent size, Replace&& replace) {
        if (!view) {
            replace();
            return true;
        }
        if (output != size || edits != view->edits) {
            output = size;
            edits = view->edits;
            reason = UpscaleReason::none;
            detail.clear();
        }
        if (reason == UpscaleReason::none) {
            try {
                replace();
                return true;
            } catch (const DeviceLost&) {
                throw;
            } catch (const VulkanSurfaceLost&) {
                throw;
            } catch (const OutOfMemory& e) {
                reason = UpscaleReason::memoryRefused;
                detail = e.what();
            } catch (const std::bad_alloc&) {
                reason = UpscaleReason::memoryRefused;
                detail = "Unable to allocate the requested Vulkan raster profile";
            } catch (const std::runtime_error& e) {
                reason = UpscaleReason::evaluationFailed;
                detail = e.what();
            }
        }
        view->state.preparing = false;
        view->state.reason = reason;
        view->state.detail = detail;
        return false;
    }
};
} // namespace engine::gpu::vk
