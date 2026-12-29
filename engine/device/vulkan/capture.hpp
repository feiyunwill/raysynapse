// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>

namespace engine::gpu::vk {
class Context;
struct Image;

// Synchronous capture of the display-encoded RGBA8 surface. Requires and
// preserves TRANSFER_SRC_OPTIMAL, including when a swapchain is in use.
void capture(Context&, const Image& color, const std::filesystem::path& path);
} // namespace engine::gpu::vk
