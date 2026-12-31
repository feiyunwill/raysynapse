// SPDX-License-Identifier: MIT
#pragma once

#include "compute.hpp"
#include <concepts>
#include <cstddef>

// What an effect needs from a graphics API, so that the effect itself is written once. Each adapter has one type of
// this shape, and an effect is a template over it. The calls resolve at build time, so they add no cost to a frame,
// and a test can record an effect without a graphics card.
namespace engine::gpu::rhi {

enum class Format : std::uint8_t { none, rgba16f };
enum class Edge : std::uint8_t { clamp, mirror };

// The number of a binding on Vulkan and in a browser, and its register on Direct3D: b, t, u or s by its access.
struct Slot {
    unsigned number;
    BindingAccess access;
    unsigned place = 0; // The register.
    Format format = Format::none; // Of an image that the program writes.
};
struct KernelDesc {
    const char *file, *entry, *label;
    std::span<const Slot> slots;
    unsigned constantBytes = 0; // Of the uniform slot. A multiple of four.
    Edge edge = Edge::clamp;    // Of the linear sampler.

    [[nodiscard]] constexpr unsigned count(BindingAccess access) const {
        unsigned found = 0;
        for (const auto& slot : slots)
            found += slot.access == access;
        return found;
    }
};

// Tables that are made and freed together, most often those of one view. The constants belong to a table and stay
// until it is filled again.
struct TableBudget {
    unsigned tables, reads, writes; // The last two are the most that one table has.
    unsigned constantBytes = 0;     // Likewise.
};

template<class Gpu>
concept EffectDevice =
    std::default_initializable<typename Gpu::Kernel> && std::movable<typename Gpu::Kernel> &&
    std::movable<typename Gpu::Image> && std::copyable<typename Gpu::Source> &&
    std::equality_comparable<typename Gpu::Source> && std::default_initializable<typename Gpu::Tables> &&
    std::movable<typename Gpu::Tables> &&
    requires(Gpu& gpu, typename Gpu::Recorder& recorder, typename Gpu::Tables& tables,
             const typename Gpu::Kernel& kernel, const typename Gpu::Image& image,
             std::span<const typename Gpu::Source> reads, std::span<const typename Gpu::Image* const> writes,
             std::span<const std::byte> constants, const char* label) {
        { gpu.kernel(KernelDesc{}) } -> std::same_as<typename Gpu::Kernel>;
        // Compute writes it, and every later pass can sample it.
        { gpu.image(Extent{}, Format::rgba16f, label) } -> std::same_as<typename Gpu::Image>;
        // Keeps what it names alive where the API does not.
        { gpu.source(image) } -> std::same_as<typename Gpu::Source>;
        { gpu.tables(TableBudget{}) } -> std::same_as<typename Gpu::Tables>;
        // Fill a table that no submitted work still reads.
        gpu.fill(tables, 0u, kernel, constants, reads, writes);
        // Wait until submitted work reads nothing that this device made. A browser tracks that by itself.
        gpu.idle();
        recorder.begin(label);
        // The dispatch replaces the whole content of each image in `writes`, and later work can sample them.
        recorder.dispatch(kernel, tables, 0u, writes, Groups{});
        recorder.end();
    };

} // namespace engine::gpu::rhi
