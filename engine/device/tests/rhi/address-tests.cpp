// SPDX-License-Identifier: MIT
// A native command list holds GPU addresses, not references. This adapter keeps only the address of
// each binding and reads the memory when the queue runs, after the caller has released the buffers.
#include "../../rhi/device.hpp"
#include <iostream>
#include <vector>

namespace {
using namespace engine::gpu::rhi;
unsigned checks = 0;
void require(bool ok, const char* cause) {
    if (!ok) throw std::runtime_error(cause);
    ++checks;
}

// Memory outlives its allocations here, so a read after a release sees poison and is no undefined behavior.
struct Heap {
    std::vector<std::byte> bytes = std::vector<std::byte>(1u << 20);
    std::uint64_t next = 256; // An address of zero stays invalid.
    unsigned live = 0;
} heap;
struct Bind {
    std::uint64_t address, size;
};
struct Queue {
    std::vector<Bind> recorded, sent;
    std::vector<std::vector<std::byte>> read;
    Ticket pending{};
    bool ran = false;
    void run() {
        for (const auto& bind : sent)
            read.emplace_back(heap.bytes.begin() + std::ptrdiff_t(bind.address),
                              heap.bytes.begin() + std::ptrdiff_t(bind.address + bind.size));
        ran = true;
    }
} queue;
} // namespace

namespace engine::gpu::rhi {
struct NativeBuffer {
    BufferDesc desc;
    std::uint64_t address;
    explicit NativeBuffer(BufferDesc d) : desc(d), address(heap.next) {
        heap.next += (d.size + 255) & ~std::uint64_t{255};
        ++heap.live;
    }
    ~NativeBuffer() {
        std::fill_n(heap.bytes.begin() + std::ptrdiff_t(address), desc.size, std::byte{0xdd});
        --heap.live;
    }
};
struct NativeImage {};
struct NativeGraphics {};
struct Adapter::Impl {};
Adapter::Adapter() : impl(std::make_unique<Impl>()) {}
Adapter::~Adapter() = default;
std::string_view Adapter::name() const noexcept { return "address fixture"; }
Limits Adapter::limits() const noexcept { return {1u << 20, 4096, 1, true}; }
std::uint32_t Adapter::rowAlignment() const noexcept { return 256; }
std::shared_ptr<NativeBuffer> Adapter::buffer(BufferDesc desc) { return std::make_shared<NativeBuffer>(desc); }
std::shared_ptr<NativeImage> Adapter::target(Extent) { return std::make_shared<NativeImage>(); }
std::shared_ptr<NativeGraphics> Adapter::graphics(const GraphicsDesc&) { return std::make_shared<NativeGraphics>(); }
void Adapter::begin() { queue.recorded.clear(); }
void Adapter::upload(NativeBuffer& to, std::span<const std::byte> bytes) {
    std::copy(bytes.begin(), bytes.end(), heap.bytes.begin() + std::ptrdiff_t(to.address));
}
void Adapter::beginColor(NativeImage&, Color) {}
void Adapter::bind(NativeGraphics&) {}
void Adapter::vertices(NativeBuffer& b, std::uint32_t) { queue.recorded.push_back({b.address, b.desc.size}); }
void Adapter::indices(NativeBuffer& b) { queue.recorded.push_back({b.address, b.desc.size}); }
void Adapter::drawIndexed(std::uint32_t) {}
void Adapter::endColor() {}
void Adapter::copy(NativeImage&, NativeBuffer&, Footprint) {}
void Adapter::submit(Ticket ticket) {
    queue.sent = queue.recorded;
    queue.pending = ticket;
}
Ticket Adapter::poll(NativeBuffer&, Footprint, std::span<std::byte>) { return queue.ran ? queue.pending : Ticket{}; }
void Adapter::abandon() noexcept { queue.recorded.clear(); }
// Closing drains the queue, as a wait on the fence does.
void Adapter::close() noexcept {
    if (queue.pending.serial && !queue.ran) queue.run();
}
} // namespace engine::gpu::rhi

namespace {
constexpr std::array<std::byte, 4> code{};
constexpr std::array attributes{Attribute{Attribute::Type::float2, 0}, Attribute{Attribute::Type::float3, 8}};
constexpr std::array<std::uint16_t, 3> order{0, 1, 2};
constexpr Extent extent{4, 4};

struct Recording {
    Device device;
    Image image = device.create(extent);
    Graphics program = device.create(GraphicsDesc{code, code, 20, attributes});
    Buffer output = device.create(BufferDesc{BufferUse::readback, 1024});
    Buffer vertex = device.create(BufferDesc{BufferUse::vertex, 60});
    Buffer index = device.create(BufferDesc{BufferUse::index16, 6});
    std::vector<std::byte> positions = std::vector<std::byte>(60, std::byte{0x2a}), pixels = std::vector<std::byte>(64);
    Ticket ticket{};
    void submit() {
        device.begin(8);
        device.upload(vertex, positions);
        device.upload(index, std::as_bytes(std::span(order)));
        device.beginColor(image, {});
        device.drawIndexed(program, vertex, 20, index, 3);
        device.endColor();
        device.copy(image, output);
        ticket = device.submit();
    }
    // Both addresses still held what the recording saw when the queue ran.
    bool intact() const {
        const auto words = std::as_bytes(std::span(order));
        return queue.read.size() == 2 && queue.read[0] == positions && std::ranges::equal(queue.read[1], words);
    }
};

void completion() {
    Recording r;
    r.submit();
    r.device.release(r.vertex);
    r.device.release(r.index);
    // New buffers cannot take the memory that the recording still names.
    const auto other = r.device.create(BufferDesc{BufferUse::vertex, 60});
    require(heap.live == 4, "A recorded address must keep its allocation after the release");
    require(!r.device.poll(r.ticket, r.pixels) && heap.live == 4, "Polling an unfinished queue freed an allocation");
    queue.run();
    require(r.intact(), "The queue read an address after its allocation was gone");
    require(heap.live == 4, "Work that nobody has seen complete freed an allocation");
    require(r.device.poll(r.ticket, r.pixels) && heap.live == 2, "Completion must free both released allocations");
    r.device.release(other);
}
void teardown() {
    {
        Recording r;
        r.submit();
        r.device.release(r.vertex);
        r.device.release(r.index);
    }
    require(queue.ran && queue.sent.size() == 2, "Teardown did not drain the queue");
    require(queue.read[0] == std::vector<std::byte>(60, std::byte{0x2a}), "Teardown freed an address before the queue ran");
    require(!heap.live, "Teardown leaked an allocation");
}
// The control. Without a recording nothing holds the allocation, and the same reads see poison.
void unrecorded() {
    Recording r;
    const auto address = heap.next;
    const auto loose = r.device.create(BufferDesc{BufferUse::vertex, 60});
    queue.sent = {{address, 60}};
    r.device.release(loose);
    queue.run();
    require(heap.live == 3 && queue.read[0] == std::vector<std::byte>(60, std::byte{0xdd}),
            "The fixture cannot see an address that outlived its allocation");
}
} // namespace

int main() try {
    for (auto run : {completion, teardown, unrecorded}) {
        heap = {};
        queue = {};
        run();
    }
    std::cout << checks << " recorded address checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
