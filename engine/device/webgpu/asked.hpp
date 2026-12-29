#pragma once
// Buffers that a pass uses only once the browser has said that it has the memory for them. The answer comes a frame or
// two later. Until then, and after a no, the pass goes on with what it has. So nothing ever binds a refused buffer.

#include "own.hpp"
#include "../clusters.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

namespace engine::webgpu {
using gpu::clusters::Fit;

// What a reason calls the buffer that the browser refused: the label that a capture of the graphics card shows.
enum class Refused { lists, readback, depth };
constexpr const char* shortOfClusters(Refused what) {
    return what == Refused::lists      ? "The graphics card has too little free memory for clusters (Virtual geometry)"
           : what == Refused::readback ? "The graphics card has too little free memory for clusters (Readback)"
                                       : "The graphics card has too little free memory for clusters (Depth bounds)";
}
constexpr const char* shortOfCulling(Refused what) {
    return what == Refused::lists      ? "The graphics card has too little free memory for occlusion culling (Occlusion culling)"
           : what == Refused::readback ? "The graphics card has too little free memory for occlusion culling (Readback)"
                                       : "The graphics card has too little free memory for occlusion culling (Depth bounds)";
}

class AskedBuffer {
  public:
    // The one in use. Null before the first take().
    operator const wgpu::Buffer&() const { return held; }
    explicit operator bool() const { return bool(held); }
    [[nodiscard]] std::uint64_t size() const { return held ? held.GetSize() : 0; }
    // Whether so many bytes are there, or come with take(). If not, asks for them or for `more`, one request at a time.
    [[nodiscard]] Fit fits(const Device& gpu, const char* label, std::uint64_t bytes, wgpu::BufferUsage usage, std::uint64_t more = 0) {
        if (size() >= bytes)
            return Fit::yes;
        if (next) {
            if (*answer == Fit::later)
                return Fit::later;
            if (*answer == Fit::no) {
                refused = asked;
                drop(gpu);
            } else if (asked >= bytes) {
                return Fit::yes;
            } else { // It is too short by now.
                drop(gpu);
            }
        }
        asked = more < bytes || refuses(more) ? bytes : more;
        if (refuses(asked))
            return Fit::no;
        const wgpu::BufferDescriptor desc{.label = label, .usage = usage, .size = asked};
        answer = std::make_shared<Fit>(Fit::later);
        gpu.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
        next = gpu.CreateBuffer(&desc);
        // A lost device answers as well, so nobody waits for ever.
        gpu.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous, [to = answer](wgpu::PopErrorScopeStatus status, wgpu::ErrorType type, wgpu::StringView) {
            *to = status == wgpu::PopErrorScopeStatus::Success && type == wgpu::ErrorType::NoError ? Fit::yes : Fit::no;
        });
        return Fit::later;
    }
    // Uses the new one from now on. Returns whether there was one.
    bool take(const Device& gpu) {
        if (!next || *answer != Fit::yes)
            return false;
        gpu.replace(held, std::exchange(next, nullptr));
        return true;
    }
    // Gives back one that is not in use.
    void drop(const Device& gpu) {
        gpu.retire(next);
        next = nullptr;
    }
    // Gives back that one too, before a frame has used it.
    void release(const Device& gpu) {
        drop(gpu);
        gpu.retire(held);
        held = nullptr;
    }
    // Whether the browser said no to about so much. Something a little shorter is not worth another question.
    [[nodiscard]] bool refuses(std::uint64_t bytes) const { return refused && bytes > refused / 4 * 3; }
    // Something changed that may help. The next request asks again.
    void retry() { refused = 0; }

  private:
    wgpu::Buffer held, next;
    std::shared_ptr<Fit> answer; // It may come after this is gone.
    std::uint64_t asked = 0, refused = 0;
};

// Buffers that are of use only together.
struct Wish {
    AskedBuffer& at;
    std::uint64_t bytes;
    wgpu::BufferUsage usage;
    std::uint64_t more = 0; // To ask for instead, so that it lasts.
};
[[nodiscard]] inline Fit fits(const Device& gpu, const char* label, std::initializer_list<Wish> wishes) {
    auto all = Fit::yes;
    for (const auto& wish : wishes)
        if (wish.at.size() < wish.bytes && wish.at.refuses(wish.bytes))
            all = Fit::no;
    if (all == Fit::yes)
        for (const auto& wish : wishes)
            if (const auto one = wish.at.fits(gpu, label, wish.bytes, wish.usage, wish.more); one == Fit::no || all == Fit::yes)
                all = one;
    if (all == Fit::no)
        for (const auto& wish : wishes)
            wish.at.drop(gpu);
    return all;
}

} // namespace engine::webgpu
