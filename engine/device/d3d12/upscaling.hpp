#pragma once

#include "context.hpp"
#include "../upscaling/fsr31.hpp"
#include "../upscaling/plan.hpp"
#include <memory>
#include <string>

namespace engine::gpu::d3d12 {

// One graph per view/target generation. This is the same FP32, narrow-format
// FSR 3.1.6 graph as WebGPU; it owns no scene, window or selection policy.
class Fsr31 {
  public:
    using Extent = upscaling::Extent;
    struct Inputs {
        Resource color, depth, motion, masks, result;
        Resource exposure; // Optional R32_FLOAT 1x1; absent means 1.
    };
    struct Ticket { std::uint64_t value = 0; };
    struct Preparation {
        enum class State { empty, pending, ready, failed } state = State::empty;
        std::string detail;
        UpscaleReason reason = UpscaleReason::none;
    };

    // Prepare once per Pipeline. Every view shares these immutable roots,
    // programs and support result; new views never load or compile a program.
    // No image/buffer allocation. Failures are cached for this device generation.
    struct Programs;
    [[nodiscard]] static std::shared_ptr<const Programs> preparePrograms(Context&, const std::filesystem::path&);
    [[nodiscard]] static Preparation programState(const Programs&);
    // Context outlives every view and its shared programs; all calls use the
    // owning render thread. Only images, descriptors and history belong here.
    explicit Fsr31(std::shared_ptr<const Programs>);
    ~Fsr31(); // Waits for this graph's last submission only during destruction.
    Fsr31(const Fsr31&) = delete;
    Fsr31& operator=(const Fsr31&) = delete;

    // Before Slot::begin. Admit actual aligned sizes, including retiring sets.
    // A refused candidate publishes nothing and drops every partial resource.
    // Pending means a preceding set is retiring; poll/retry without a GPU wait.
    [[nodiscard]] bool prepare(Extent render, Extent output,
                               std::uint64_t budgetBytes = upscaling::viewBudget);
    [[nodiscard]] Preparation preparation();
    // Before Slot::begin. Repeated handles are a no-op; replaced descriptor
    // heaps and their borrowed resources retire after their submission fence.
    void bindInputs(const Inputs&);

    // The slot has waited for this flight before encode. All inputs enter and
    // leave NON_PIXEL_SHADER_RESOURCE. Result enters UNORDERED_ACCESS and leaves
    // NON_PIXEL_SHADER_RESOURCE. Depth is R32_TYPELESS with its R32_FLOAT SRV;
    // colour/result/motion are RGBA16F and masks RG8_UNORM. Colour has render
    // extent; the depth/motion/mask scene extent may be larger. Result alpha is
    // physical axial depth. No image, buffer or descriptor allocation here.
    // Internal resources return to COMMON, including when a later caller pass
    // discards this whole command list. Submit or discard before another encode.
    [[nodiscard]] Ticket encode(List&, upscaling::fsr31::Constants, UINT flight);
    // Report the serial returned by this Context for the list containing
    // encode. A transfer or prefix can complete before the upload is read.
    // The range check cannot identify which list owns an in-range serial.
    // Invalid notifications leave the ticket pending for a corrected serial.
    void submitted(Ticket, UINT64 serial);
    void discarded(Ticket); // Only for a list that was never submitted.
    void reset(); // Next encode resets AMD accumulation/frame info, retaining luma/colour.
    void release(); // Fence-retire active images/bindings; already idle is a no-op.
    [[nodiscard]] std::uint64_t bytes() const; // Accepted and retiring aligned owned bytes.
    [[nodiscard]] UpscaleFormatTier formatTier() const { return UpscaleFormatTier::narrow; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace engine::gpu::d3d12
