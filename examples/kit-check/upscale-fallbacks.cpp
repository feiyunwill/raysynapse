// SPDX-License-Identifier: MIT
// Standalone Windows CI check proving that missing file, wrong file, foreign
// card and refused memory all fall back cleanly on WARP with zero leaks.
// --signed-amd and --signed-nvidia draw with the signed files of a folder on the hardware adapter.
#include "upscaling/upscale-fallbacks.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char** argv) try {
    std::vector<std::string_view> args(argv + 1, argv + argc);
    const bool debug = std::erase(args, "--debug") > 0;
    const bool software = std::erase(args, "--software") > 0;
    std::string_view singleCase;
    if (const auto at = std::ranges::find(args, "--case"); at != args.end() && at + 1 != args.end()) {
        singleCase = *(at + 1);
        args.erase(at, at + 2);
    }
    std::string_view signedFolder;
    bool nvidia = false;
    for (const std::string_view name : {"--signed-amd", "--signed-nvidia"})
        if (const auto at = std::ranges::find(args, name); at != args.end() && at + 1 != args.end()) {
            nvidia = name == "--signed-nvidia";
            signedFolder = *(at + 1);
            args.erase(at, at + 2);
        }
    if (args.size() != 1 || args[0].starts_with("--"))
        throw std::runtime_error("Usage: kit-check-upscale-fallbacks <new folder> [--software] [--debug] [--case <name> | --signed-amd <folder> | --signed-nvidia <folder>]");
    const std::filesystem::path out = std::filesystem::absolute(args[0]);
    const std::filesystem::path shaders = std::filesystem::absolute(argv[0]).parent_path() / "shaders";
    if (!std::filesystem::create_directories(out))
        throw std::runtime_error("Choose a fresh output folder: " + out.string());
    if (!signedFolder.empty()) {
        upscale_fallbacks::detail::caseSigned(shaders, out, nvidia, signedFolder, debug);
        return 0;
    }
    if (!singleCase.empty())
        return upscale_fallbacks::runOne(shaders, out, singleCase, debug, software);
    return upscale_fallbacks::runAll(out, debug, software);
} catch (const std::exception& error) {
    std::cerr << "FAIL upscale-fallbacks: " << error.what() << '\n';
    return 1;
}
