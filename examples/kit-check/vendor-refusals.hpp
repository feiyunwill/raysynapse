#pragma once
#include <filesystem>
#include <string_view>
int vendorRefusals(const std::filesystem::path& root, const std::filesystem::path& out,
                   std::string_view scene, bool debug, bool shaders, bool software);
