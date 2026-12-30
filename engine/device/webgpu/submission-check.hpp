// SPDX-License-Identifier: MIT
#pragma once

#include <webgpu/webgpu_cpp.h>
#include <atomic>
#include <iterator>
#include <string>
#include <string_view>
#include <memory>
#include <stdexcept>

namespace engine::webgpu {
// WebGPU can reject a submission after the recording call has returned.
// A rejection invalidates decisions that relied on those commands. Each owner
// has its own flag, so callbacks cannot invalidate a replacement after teardown.
class SubmissionCheck {
  public:
    void check(const char* recovery) const {
        if (failure && failure->ready.load()) {
            const auto& why = failure->message;
            throw std::runtime_error(why.empty() ? std::string(recovery) : std::string(recovery) + ". " + why);
        }
    }

    // Limit error scopes to the renderer's operations. Never enclose host code.
    template<class Send>
    void observe(const wgpu::Device& device, Send send) {
        if (!failure)
            failure = std::make_shared<Failure>();
        for (auto filter : filters)
            device.PushErrorScope(filter);
        try {
            send();
        } catch (...) {
            close(device);
            throw;
        }
        close(device);
    }

  private:
    static constexpr wgpu::ErrorFilter filters[]{wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::OutOfMemory,
                                                  wgpu::ErrorFilter::Validation};
    struct Failure {
        std::atomic_flag claimed;
        std::atomic_bool ready{};
        std::string message;
    };
    std::shared_ptr<Failure> failure;

    void close(const wgpu::Device& device) {
        for (unsigned i = 0; i < std::size(filters); ++i)
            device.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous,
                [first = failure](wgpu::PopErrorScopeStatus status, wgpu::ErrorType type, wgpu::StringView why) {
                    if ((status == wgpu::PopErrorScopeStatus::Success && type == wgpu::ErrorType::NoError) ||
                        first->claimed.test_and_set())
                        return;
                    try {
                        first->message = std::string_view(why).substr(0, 6000);
                    } catch (const std::bad_alloc&) {
                        // A reporting allocation can fail after device memory exhaustion.
                    }
                    first->ready.store(true);
                });
    }
};
} // namespace engine::webgpu
