#pragma once

#include "upscaling.hpp"
#include "../upscaling/cloud-inputs.hpp"
#include <array>
#include "upscale/vendor.hpp"

namespace engine::gpu::d3d12 {

// Optional per-view bridge. No factory is installed in a game which does not
// prepare upscaling. Preparation runs between frames, before Slot::begin.
class UpscalePart {
  public:
    using Extent = upscaling::Extent;
    using Ticket = Fsr31::Ticket;
    using CloudInputs = upscaling::CloudInputs<ID3D12Resource*, GpuAddress>;
    struct Inputs { Resource color, motion, depth, reflection; };
    struct Status {
        enum class State { empty, preparing, ready, failed } state = State::empty;
        bool spatialReady = false;
        UpscaleActive provider = UpscaleActive::off;
        Extent render{}, output{};
        UpscaleReason reason = UpscaleReason::none;
        std::string detail;
        std::uint64_t bytes = 0;
    };
    virtual ~UpscalePart() = default;
    virtual void prepareSpatial(const Inputs&) = 0;
    virtual void prepare(Extent, Extent, std::uint64_t budgetBytes, bool compositeSnapshot = false) = 0;
    // Clear once before the scene, then keep the RG8 mask in RENDER_TARGET
    // until encode(). Only blended camera pipelines attach its view.
    virtual void beginMasks(List&) = 0;
    virtual D3D12_CPU_DESCRIPTOR_HANDLE maskView() const = 0;
    // Scene color/motion enter and leave RENDER_TARGET. These calls use private
    // heaps/root bindings; the caller restores camera bindings before drawing.
    virtual void snapshot(List&, GpuAddress frame) = 0;
    virtual void composite(List&, GpuAddress frame) = 0;
    [[nodiscard]] virtual bool prepareClouds(const CloudInputs&) = 0;
    // The flight has completed its preceding submission. Returns true when GPU
    // passes ran (caller restores heap/root/targets/viewport). Scene motion
    // enters and leaves RENDER_TARGET; snapshot enters and leaves compute read.
    [[nodiscard]] virtual bool clouds(List&, UINT flight, bool reset) = 0;
    virtual void reactive(List&, GpuAddress frame, std::array<unsigned, 4> rectangle) = 0;
    // Reuse the optional snapshot for reflected radiance between frames.
    // Compare before the composite snapshot. After all composites replace
    // only its RGB with reflected radiance, preserving early receiver depth.
    // Call the comparison only when this view's preceding reflection is valid.
    virtual void reflectionMask(List&, GpuAddress frame) = 0;
    virtual void reflectionSnapshot(List&, GpuAddress frame) = 0;
    virtual void prepareVendor(upscale::vendor::Adapter&, const upscale::vendor::Settings&, std::uint64_t, bool = false) {}
    virtual const upscale::vendor::Selection* vendorSelection() const noexcept { return nullptr; }
    virtual bool vendorActive() const noexcept { return false; }
    struct VendorProgress {
        bool transferSubmitted = false, sceneClosed = false, vendorSubmitted = false, sceneSubmitted = false;
    };
    // Once evaluation succeeds, submit scene input, then the isolated provider list. Reset the
    // original list (never its allocator) for the caller's display commands.
    // False leaves display untouched; all submitted fences remain in Context.
    virtual bool evaluateVendor(List&, ID3D12CommandAllocator&, upscale::vendor::Frame, GpuAddress, UINT,
                                VendorProgress* = nullptr, List* = nullptr) { return false; }
    virtual Status status() = 0;
    virtual std::uint64_t bytes() const noexcept = 0;
    virtual std::uint64_t vendorBytes() const noexcept { return 0; }
    // Scene color/motion enter and leave PIXEL_SHADER_RESOURCE; depth enters
    // and leaves DEPTH_WRITE. Target is already RENDER_TARGET. All heaps/root
    // bindings are private; the caller rebinds its own before subsequent draws.
    // Exposure borrows the output pass's previous adapted state; only a linear
    // finish reads it.
    virtual Ticket encode(List&, upscaling::fsr31::Constants, GpuAddress frame,
                          D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, UINT flight,
                          GpuAddress exposure) = 0;
    virtual void spatial(List&, Extent render, Extent output, GpuAddress frame,
                         D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, GpuAddress exposure) = 0;
    virtual void submitted(Ticket, UINT64 serial) = 0;
    virtual void discarded(Ticket) = 0;
    virtual void release() = 0;
    virtual void reset() = 0;
    // Exposed linear RGB and physical axial depth in alpha, until next prepare.
    virtual ID3D12Resource* result() const = 0;
    // The same allocation may hold opaque motion after previous-history reads
    // and before encode() replaces it with the current sharp colour/depth.
    virtual D3D12_CPU_DESCRIPTOR_HANDLE resultView() const = 0;
};

// One prepared bundle per Pipeline/device generation, retained across target
// replacement. Immutable program/support results are shared; each makeView()
// owns its images/history. Future vendor providers keep their device session
// and queried support here, and their view context in the returned part.
class UpscaleShared {
  public:
    virtual ~UpscaleShared() = default;
    // A cached preparation refusal still creates a view with the same reason
    // and an independent spatial fallback when its programs are available.
    [[nodiscard]] virtual std::unique_ptr<UpscalePart> makeView() const = 0;
};
inline std::shared_ptr<const UpscaleShared> (*makeUpscale)(Context&, const std::filesystem::path&, bool photometric) = nullptr;

} // namespace engine::gpu::d3d12
