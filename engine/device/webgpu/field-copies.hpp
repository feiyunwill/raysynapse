#pragma once

#include "own.hpp"
#include "../field.hpp"
#include <webgpu/webgpu_cpp.h>
#include <algorithm>
#include <atomic>
#include <concepts>
#include <memory>
#include <optional>
#include <stdexcept>

namespace engine::webgpu {
class FieldCopies {
    static constexpr uint64_t trailer = 8;
    enum class Result { pending, ready, failed };

  public:
    struct Slot : gpu::detail::FieldTicket {
        wgpu::Buffer staging;
        std::shared_ptr<std::atomic<Result>> status;
        bool confirmed = false;

        // Keep the concrete device so renderer-owned buffers are tracked.
        // A standalone copy queue can use the native WebGPU device directly.
        template<std::derived_from<wgpu::Device> Owner>
        void prepare(const Owner& device, const wgpu::Buffer& source) {
            if (!staging) {
                constexpr auto maxBytes = uint64_t(gpu::FieldCopy::maxRecords) * sizeof(glm::vec4);
                const wgpu::BufferDescriptor desc{.label = "Readback", .usage =
                                                      wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
                                                  .size = std::min(maxBytes, source.GetSize()) + trailer};
                staging = device.CreateBuffer(&desc);
                if (!staging)
                    throw std::runtime_error("Cannot allocate WebGPU field readback");
            }
            if (!status)
                status = std::make_shared<std::atomic<Result>>(Result::pending);
        }

        template<std::derived_from<wgpu::Device> Owner>
        void encode(const Owner& device, const wgpu::CommandEncoder& encoder,
                    const wgpu::Buffer& source, gpu::FieldCopy request) {
            prepare(device, source);
            // A successful map alone does not prove that the command buffer
            // ran. Poison a trailer independently of this encoder. Only a
            // successful submission can clear it alongside the payload copy.
            const auto bytes = request.count * sizeof(glm::vec4);
            constexpr uint32_t pending = 1;
            device.GetQueue().WriteBuffer(staging, bytes, &pending, sizeof(pending));
            encoder.CopyBufferToBuffer(source, request.first * sizeof(glm::vec4), staging, 0, bytes);
            encoder.ClearBuffer(staging, bytes, sizeof(pending));
        }

        // A map can complete after the player or its pipeline is destroyed.
        // Only this independent status word survives in the callback.
        void submitted(gpu::FieldCopy request) {
            if (!publish(request))
                throw std::invalid_argument("Publish an accepted field copy once, with its tag");
            confirmed = false;
            status->store(Result::pending);
            staging.MapAsync(wgpu::MapMode::Read, 0, request.count * sizeof(glm::vec4) + trailer,
                             wgpu::CallbackMode::AllowSpontaneous,
                             [result = status](wgpu::MapAsyncStatus mapped, wgpu::StringView) {
                                 result->store(mapped == wgpu::MapAsyncStatus::Success ? Result::ready
                                                                                       : Result::failed);
                             });
        }
    };

    // Admission precedes surface acquisition and all queue writes. Only
    // submitted() publishes a ticket, so a dropped frame consumes no slot.
    Slot* available(uint64_t tag) { return gpu::detail::fieldCopySlot(slots, tag); }

    [[nodiscard]] std::optional<unsigned> index(const Slot* slot) const {
        return slot ? std::optional<unsigned>(unsigned(slot - slots.data())) : std::nullopt;
    }

    // Only the renderer owns the persistent simulation. A failed transfer
    // with an uncleared sentinel means its last state cannot be trusted.
    void checkSubmission() {
        for (auto& slot : slots)
            if (slot.ticket.tag && !slot.confirmed && slot.status->load() == Result::ready)
                checkMarker(slot, slot.ticket.count * sizeof(glm::vec4));
        if (uncertain)
            throw std::runtime_error("Unconfirmed WebGPU field update. Recreate the pipeline and restore the field");
    }

    bool poll(uint64_t tag, std::span<glm::vec4> destination) {
        auto& slot = gpu::detail::fieldCopyForPoll(slots, tag, destination.size());
        const auto result = slot.status->load();
        if (result == Result::pending)
            return false;
        slot.consume();
        if (result == Result::failed) {
            slot.staging = nullptr;
            throw std::runtime_error("WebGPU field mapping failed");
        }
        if (!slot.confirmed)
            checkMarker(slot, destination.size_bytes());
        const auto copied = slot.staging.ReadMappedRange(0, destination.data(), destination.size_bytes());
        slot.staging.Unmap();
        if (copied != wgpu::Status::Success) {
            slot.staging = nullptr;
            throw std::runtime_error("Cannot read WebGPU field mapping");
        }
        return true;
    }

  private:
    void checkMarker(Slot& slot, size_t bytes) {
        uint32_t marker = 1;
        if (slot.staging.ReadMappedRange(bytes, &marker, sizeof(marker)) != wgpu::Status::Success || marker) {
            uncertain = true;
            slot.consume();
            slot.staging.Unmap();
            slot.staging = nullptr;
            throw std::runtime_error("WebGPU field copy did not complete. Recreate the pipeline and restore the field");
        }
        slot.confirmed = true;
    }

    std::array<Slot, gpu::FieldCopy::slots> slots;
    bool uncertain = false;
};
} // namespace engine::webgpu
