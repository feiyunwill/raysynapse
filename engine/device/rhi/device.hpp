// SPDX-License-Identifier: MIT
#pragma once

#include "adapter.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace engine::gpu::rhi {

struct BufferData { std::shared_ptr<NativeBuffer> object; BufferDesc desc; };
struct TargetData { std::shared_ptr<NativeImage> object; Extent extent; };
struct ProgramData { std::shared_ptr<NativeGraphics> object; std::uint32_t stride; };

// Compare logical lengths. Copy alignment can increase the native allocation,
// but it must never increase the amount of vertex or index data a draw sees.
inline void checkIndexed(BufferDesc vertices, BufferDesc indices, std::uint32_t layoutStride,
                         std::uint32_t stride, std::uint32_t count) {
    if (!stride || layoutStride != stride || vertices.use != BufferUse::vertex ||
        !vertices.size || vertices.size % stride)
        throw std::invalid_argument("Wrong vertex binding or stride");
    if (indices.use != BufferUse::index16 || indices.size % sizeof(std::uint16_t) ||
        !count || count > indices.size / sizeof(std::uint16_t))
        throw std::invalid_argument("Invalid 16-bit index range");
}

// Single-flight offscreen device. Each recording uploads complete inputs,
// renders one color pass, then copies the output for asynchronous readback.
// Bad arguments can be corrected. A native recording error abandons the batch.
class Device final {
  public:
#ifdef RHI_TEST_FAILURES
    explicit Device(Fault fault = Fault::none) : adapter(fault) {}
#else
    Device() = default;
#endif
    ~Device() {
        abandon();
        // Drain the native queue, or detach a browser completion that owns the
        // exact objects it needs. Never release pins on a failed signal alone.
        adapter.close();
        flight.queueDestroyed(session.domain());
    }

    [[nodiscard]] std::string_view name() const noexcept { return adapter.name(); }
    [[nodiscard]] Limits limits() const noexcept { return adapter.limits(); }
    [[nodiscard]] Footprint footprint(Extent size) const {
        return rgba8Footprint(size, adapter.limits(), adapter.rowAlignment());
    }
    [[nodiscard]] QueueState state() const noexcept { return flight.state(); }

    Buffer create(BufferDesc desc) {
        requireLive();
        if (desc.use != BufferUse::vertex && desc.use != BufferUse::index16 && desc.use != BufferUse::readback)
            throw std::invalid_argument("Unsupported buffer usage");
        if (!desc.size || desc.size > limits().maxBufferBytes ||
            (desc.use == BufferUse::index16 && desc.size % sizeof(std::uint16_t)))
            throw std::length_error("Incompatible buffer size");
        return buffers.create(adapter.buffer(desc), desc);
    }

    Image create(Extent size) {
        requireLive();
        (void)footprint(size);
        return images.create(adapter.target(size), size);
    }

    Graphics create(const GraphicsDesc& desc) {
        requireLive();
        if (desc.vertex.empty() || desc.fragment.empty() || desc.inputs.empty() ||
            desc.inputs.size() > 16 || !desc.stride || desc.stride > 2048 || desc.stride % 4)
            throw std::invalid_argument("Invalid graphics program or input layout");
        for (const auto& attribute : desc.inputs) {
            const auto width = attribute.type == Attribute::Type::float2 ? 8u :
                               attribute.type == Attribute::Type::float3 ? 12u : 0u;
            if (attribute.offset % 4 || !ByteRange{attribute.offset, width}.fits(desc.stride))
                throw std::invalid_argument("Vertex attribute outside its stride");
        }
        return programs.create(adapter.graphics(desc), desc.stride);
    }

    void release(Buffer id) { buffers.release(id); }
    void release(Image id) { images.release(id); }
    void release(Graphics id) { programs.release(id); }

    // Only the adapter's submit operation can write to a queue. Descriptions,
    // lifetime references and encoder capacity are checked before that call.
    void begin(std::size_t references) {
        if (flight.state() != QueueState::idle || serial == UINT64_MAX - 1)
            throw std::logic_error("The graphics slot is unavailable");
        uploads.reserve(references);
        flight.begin(session, references);
        encode([&] { adapter.begin(); });
    }

    // Readback storage can also be prefilled before the copy. A sentinel
    // makes missed or partial writes observable even on reused allocations.
    void upload(Buffer id, std::span<const std::byte> bytes) {
        outsidePass();
        if (written.id.generation || uploaded(id))
            throw std::logic_error("Upload once before drawing");
        const auto data = buffers.get(id);
        if (bytes.size() != data->desc.size) throw std::length_error("Incomplete buffer upload");
        // Validate the entire bound index view once. The bytes are caller-owned
        // and may be unaligned or gone by the time the draw is recorded.
        std::uint32_t vertices = 0;
        if (data->desc.use == BufferUse::index16) {
            for (std::size_t offset = 0; offset < bytes.size(); offset += sizeof(std::uint16_t)) {
                std::uint16_t index;
                std::memcpy(&index, bytes.data() + offset, sizeof(index));
                vertices = std::max(vertices, std::uint32_t{index} + 1);
            }
        }
        flight.pinResolved(data);
        encode([&] { adapter.upload(*data->object, bytes); });
        uploads.push_back({id, vertices});
    }

    void beginColor(Image id, Color clear) {
        outsidePass();
        if (written.id.generation) throw std::logic_error("Offscreen pass already recorded");
        const auto& data = flight.retain(images, id);
        encode([&] { adapter.beginColor(*data.object, clear); });
        active = id;
    }

    void drawIndexed(Graphics pipeline, Buffer vertex, std::uint32_t stride,
                     Buffer index, std::uint32_t count) {
        insidePass();
        const auto program = programs.get(pipeline);
        const auto v = buffers.get(vertex);
        const auto i = buffers.get(index);
        checkIndexed(v->desc, i->desc, program->stride, stride, count);
        const auto* indices = uploaded(index);
        if (!uploaded(vertex) || !indices || indices->vertices > v->desc.size / stride)
            throw std::invalid_argument("Uninitialized input or out-of-range vertex index");
        flight.pinResolved(program, v, i);
        encode([&] {
            adapter.bind(*program->object);
            adapter.vertices(*v->object, stride);
            adapter.indices(*i->object);
            adapter.drawIndexed(count);
        });
    }

    void endColor() {
        insidePass();
        encode([&] { adapter.endColor(); });
        written = active;
        active = {};
    }

    void copy(Image image, Buffer output) {
        outsidePass();
        if (image != written || !image.id.generation)
            throw std::invalid_argument("Cannot copy an unwritten target");
        const auto src = images.get(image);
        const auto dst = buffers.get(output);
        const auto rows = footprint(src->extent);
        if (dst->desc.use != BufferUse::readback || dst->desc.size != rows.size)
            throw std::invalid_argument("Wrong readback buffer or footprint");
        flight.pinResolved(src, dst);
        encode([&] { adapter.copy(*src->object, *dst->object, rows); });
        layout = rows;
        readback = dst->object.get();
    }

    Ticket submit() {
        if (flight.state() != QueueState::preparing || !readback)
            throw std::logic_error("Missing readback copy");
        flight.seal(session, ++serial);
        flight.submitting();
        try {
            adapter.submit(flight.ticket());
        } catch (...) {
            session.invalidate();
            throw;
        }
        flight.signalled();
        return flight.ticket();
    }

    [[nodiscard]] bool poll(Ticket expected, std::span<std::byte> destination) {
        if (flight.state() != QueueState::submitted || expected != flight.ticket() || !readback)
            throw std::logic_error("Invalid readback ticket or state");
        if (destination.size() != (layout.size / layout.rowPitch) * layout.rowBytes)
            throw std::length_error("Supply tight RGBA8 rows for the readback");
        try {
            const auto done = adapter.poll(*readback, layout, destination);
            if (done == Ticket{}) return false;
            if (done != expected || !flight.complete(done))
                throw std::runtime_error("Mismatched device completion");
        } catch (...) {
            flight.quarantine();
            session.invalidate();
            throw;
        }
        reset();
        return true;
    }

    void abandon() noexcept {
        if (flight.state() != QueueState::preparing && flight.state() != QueueState::recorded) return;
        adapter.abandon();
        (void)flight.abandon();
        reset();
    }

  private:
    template<class Action>
    void encode(Action action) {
        try {
            action();
        } catch (...) {
            abandon();
            throw;
        }
    }

    struct Upload {
        Buffer buffer;
        std::uint32_t vertices;
    };

    [[nodiscard]] const Upload* uploaded(Buffer id) const noexcept {
        for (const auto& upload : uploads)
            if (upload.buffer == id) return &upload;
        return nullptr;
    }

    void requireLive() const {
        if (!session.accepts(session.domain())) throw std::logic_error("The device has been lost");
    }

    void outsidePass() const {
        if (flight.state() != QueueState::preparing || active.id.generation || readback)
            throw std::logic_error("Operation requires an open recording outside the render pass");
    }

    void insidePass() const {
        if (flight.state() != QueueState::preparing || !active.id.generation)
            throw std::logic_error("Operation requires an active render pass");
    }

    void reset() noexcept {
        uploads.clear();
        readback = nullptr;
        active = written = {};
    }

    Adapter adapter;
    Session session;
    Storage<Buffer, BufferData> buffers{session};
    Storage<Image, TargetData> images{session};
    Storage<Graphics, ProgramData> programs{session};
    Flight flight;
    std::vector<Upload> uploads;
    std::uint64_t serial = 0;
    Image active{}, written{};
    NativeBuffer* readback = nullptr;
    Footprint layout{};
};

} // namespace engine::gpu::rhi
