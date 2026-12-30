// SPDX-License-Identifier: MIT
#pragma once

#include "flight.hpp"
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

namespace engine::gpu::rhi {

enum class BufferUse { vertex, index16, readback };
struct BufferDesc {
    BufferUse use;
    std::uint64_t size;
};

struct Attribute {
    enum class Type { float2, float3 };
    Type type;
    std::uint32_t offset;
};

struct GraphicsDesc {
    std::span<const std::byte> vertex, fragment;
    std::uint32_t stride;
    std::span<const Attribute> inputs; // Locations 0..n-1, TEXCOORD0..n-1.
};

struct Color {
    float r, g, b, a;
};

#ifdef RHI_TEST_FAILURES
enum class Fault { none, partialCreation, lostSignal, afterUpload };
#endif

struct NativeBuffer;
struct NativeImage;
struct NativeGraphics;

// One concrete implementation per target. Native objects never escape this
// private interface. The device owner checks ranges and retains their backing
// before recording. This first recording path uses a single ordered flight.
class Adapter final {
  public:
#ifdef RHI_TEST_FAILURES
    explicit Adapter(Fault fail = Fault::none);
#else
    Adapter();
#endif
    ~Adapter();
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    [[nodiscard]] std::string_view name() const noexcept;
    [[nodiscard]] Limits limits() const noexcept;
    [[nodiscard]] std::uint32_t rowAlignment() const noexcept;
    [[nodiscard]] std::shared_ptr<NativeBuffer> buffer(BufferDesc);
    [[nodiscard]] std::shared_ptr<NativeImage> target(Extent);
    [[nodiscard]] std::shared_ptr<NativeGraphics> graphics(const GraphicsDesc&);

    void begin();
    void upload(NativeBuffer&, std::span<const std::byte>);
    void beginColor(NativeImage&, Color);
    void bind(NativeGraphics&);
    void vertices(NativeBuffer&, std::uint32_t stride);
    void indices(NativeBuffer&);
    void drawIndexed(std::uint32_t count);
    void endColor();
    void copy(NativeImage&, NativeBuffer&, Footprint);
    void submit(Ticket ticket);
    // Pending returns an empty ticket without touching the destination. On success copy
    // tight, top-to-bottom RGBA8 rows into the caller's current memory only.
    [[nodiscard]] Ticket poll(NativeBuffer&, Footprint, std::span<std::byte> destination);
    void abandon() noexcept;
    void close() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace engine::gpu::rhi
