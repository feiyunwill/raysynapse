// SPDX-License-Identifier: MIT
#pragma once

#include "focus-graph.hpp"

namespace engine::gpu::passes {

// Only the final list can contain these operations. Earlier scene, upload
// and provider submissions have their own owners and completion signals.
// A lease is a checked identity table. Native ownership stays with the
// view slot or, for WebGPU, the submitted command buffer.
struct FrameImports {
    focus::Lease lens;
    rhi::Lease<16> field;

    template<class Completed>
    void retire(Completed completed) {
        each([&](auto& lease) {
            if (lease.state() == rhi::QueueState::idle) return;
            const auto ticket = lease.ticket();
            if (lease.state() != rhi::QueueState::submitted || !completed(ticket.serial) || !lease.complete(ticket))
                throw std::logic_error("The GPU has not released this recording");
        });
    }

    void submitting() {
        each([](auto& lease) {
            if (lease.state() != rhi::QueueState::idle) lease.submitting();
        });
    }

    void rejected() noexcept {
        each([](auto& lease) { lease.rejected(); });
    }

    void submitted(std::uint64_t serial) noexcept {
        each([&](auto& lease) {
            if (lease.state() != rhi::QueueState::idle)
                lease.submitted({lease.ticket().domain, serial});
        });
    }

    void finished(std::uint64_t serial, bool success) noexcept {
        each([&](auto& lease) {
            if (lease.state() == rhi::QueueState::idle) return;
            if (!success || !lease.complete({lease.ticket().domain, serial}))
                lease.quarantine();
        });
    }

    // Leaving the recorder cannot release an accepted or uncertain list.
    struct Recording {
        FrameImports& imports;
        ~Recording() { imports.each([](auto& lease) { (void)lease.abandon(); }); }
    };

  private:
    template<class F>
    void each(F visit) {
        visit(lens);
        visit(field);
    }
};

} // namespace engine::gpu::passes
