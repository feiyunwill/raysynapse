#pragma once
#include <filesystem>
#include <string>

namespace engine::webgpu {
enum class UpscaleGroupStatus { loading, ready, failed };
// First call starts the optional fetch. Poll between frames; never blocks the
// caller's loop. Copies all programs into the requested shader directory before
// returning ready. No call is made for an absent Quality::upscale.
[[nodiscard]] UpscaleGroupStatus upscaleGroup(const std::filesystem::path& shaderDirectory, std::string& error);
// The next call fetches again after a failure. A host that installs the programs itself keeps its own answer.
void forgetUpscaleGroup(const std::filesystem::path& shaderDirectory);
}
