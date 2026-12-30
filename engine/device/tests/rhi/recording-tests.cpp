// SPDX-License-Identifier: MIT
// Link this file alone. It provides the test adapter for the same Device as indexed.cpp.
#include "../../rhi/device.hpp"
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace engine::gpu::rhi;
constexpr Extent odd{127, 73};
constexpr Color clear{0.25f, 0.5f, 0.75f, 1.f};
constexpr std::array attributes{Attribute{Attribute::Type::float2, 0}, Attribute{Attribute::Type::float3, 8}};
constexpr std::array<std::byte, 4> code{};
constexpr std::array<std::byte, 80> vertexBytes{};
constexpr std::array<std::uint16_t, 3> order{1, 2, 3};
constexpr GraphicsDesc layout{code, code, 20, attributes};
constexpr auto poison = std::byte{0x5a};
unsigned checks = 0;

void require(bool ok, const char* cause) {
    if (!ok)
        throw std::runtime_error(cause);
    ++checks;
}

// The observer retains no native resources, including the program's child allocation.
struct Probe {
    Limits limits{1u << 20, 4096, 1, true};
    std::uint32_t alignment = 256;
    bool failBegin = false, failPoll = false, failDraw = false;
    std::optional<Ticket> completion;
    Ticket submitted{};
    std::vector<std::string_view> commands;
    std::vector<std::weak_ptr<void>> pins;
    std::size_t aliveAtClose = 0;
    std::size_t acceptedCommands = 0;
    unsigned creates = 0, submits = 0, polls = 0, abandons = 0, closes = 0;
    std::size_t alive() const {
        return static_cast<std::size_t>(std::count_if(pins.begin(), pins.end(), [](auto& p) { return !p.expired(); }));
    }
    template <class T> auto create(T value) {
        ++creates;
        auto native = std::make_shared<T>(std::move(value));
        pins.emplace_back(native);
        return native;
    }
};
Probe probe;

template <class Run> void refused(const char* label, Run run) {
    const auto creates = probe.creates, submits = probe.submits, polls = probe.polls;
    const auto calls = probe.commands.size();
    try {
        run();
    } catch (const std::logic_error&) {
        require(probe.creates == creates && probe.submits == submits && probe.polls == polls &&
                    probe.commands.size() == calls,
                label);
        return;
    }
    throw std::runtime_error(std::string("Accepted invalid request: ") + label);
}
template <class Run> void fault(const char* label, Run run) {
    try {
        run();
    } catch (const std::runtime_error&) {
        ++checks;
        return;
    }
    throw std::runtime_error(std::string("Missed injected fault: ") + label);
}
} // namespace

namespace engine::gpu::rhi {
struct NativeBuffer {
    BufferDesc desc;
    std::uint64_t padded;
};
struct NativeImage {
    Extent size;
};
struct NativeGraphics {
    std::shared_ptr<int> child;
};
struct Adapter::Impl {
    NativeBuffer* output = nullptr;
    Ticket accepted{};
#ifdef RHI_TEST_FAILURES
    Fault failure = Fault::none;
#endif
};
#ifdef RHI_TEST_FAILURES
Adapter::Adapter(Fault fail) : impl(std::make_unique<Impl>()) {
    impl->failure = fail;
    if (fail == Fault::partialCreation)
        throw std::runtime_error("Partial creation");
}
#else
Adapter::Adapter() : impl(std::make_unique<Impl>()) {}
#endif
Adapter::~Adapter() = default;
std::string_view Adapter::name() const noexcept {
    return "recording fixture";
}
Limits Adapter::limits() const noexcept {
    return probe.limits;
}
std::uint32_t Adapter::rowAlignment() const noexcept {
    return probe.alignment;
}

std::shared_ptr<NativeBuffer> Adapter::buffer(BufferDesc desc) {
    return probe.create(NativeBuffer{desc, (desc.size + 3) & ~std::uint64_t{3}});
}
std::shared_ptr<NativeImage> Adapter::target(Extent size) {
    return probe.create(NativeImage{size});
}
std::shared_ptr<NativeGraphics> Adapter::graphics(const GraphicsDesc&) {
    auto graphics = probe.create(NativeGraphics{std::make_shared<int>(17)});
    probe.pins.emplace_back(graphics->child);
    return graphics;
}
void Adapter::begin() {
    probe.commands.push_back("begin");
    if (probe.failBegin)
        throw std::runtime_error("Begin failed");
}
void Adapter::upload(NativeBuffer& destination, std::span<const std::byte> bytes) {
    require(bytes.size() == destination.desc.size, "Native upload length");
    probe.commands.push_back("upload");
}
void Adapter::beginColor(NativeImage& image, Color value) {
    require(image.size == odd && value.r == clear.r && value.a == clear.a, "Wrong target or clear");
    probe.commands.push_back("color");
}
void Adapter::bind(NativeGraphics& graphics) {
    require(*graphics.child == 17, "Lost program dependency");
    probe.commands.push_back("bind");
}
void Adapter::vertices(NativeBuffer& buffer, std::uint32_t stride) {
    require(buffer.desc.use == BufferUse::vertex && stride == 20, "Wrong vertex binding");
    probe.commands.push_back("vertices");
}
void Adapter::indices(NativeBuffer& buffer) {
    require(buffer.desc.use == BufferUse::index16 && buffer.desc.size == 6 && buffer.padded == 8,
            "Index padding changed");
    probe.commands.push_back("indices");
}
void Adapter::drawIndexed(std::uint32_t count) {
    require(count == 3, "Draw used padded indices");
    probe.commands.push_back("draw");
    if (probe.failDraw) throw std::runtime_error("Partial recording");
}
void Adapter::endColor() {
    probe.commands.push_back("end");
}
void Adapter::copy(NativeImage& image, NativeBuffer& output, Footprint fp) {
    require(image.size == odd && fp.rowBytes == 508 && fp.rowPitch == 512 && fp.size == output.desc.size &&
                output.desc.use == BufferUse::readback,
            "Wrong native copy");
    impl->output = &output;
    probe.commands.push_back("copy");
}
void Adapter::submit(Ticket ticket) {
    ++probe.submits;
    probe.commands.push_back("submit");
    probe.submitted = impl->accepted = ticket;
    probe.acceptedCommands = probe.commands.size();
#ifdef RHI_TEST_FAILURES
    if (impl->failure == Fault::afterUpload) {
        require(probe.commands.at(1) == "upload", "Missing prefix");
        probe.acceptedCommands = 2; // begin and one upload reached the queue
        throw std::runtime_error("Accepted prefix");
    }
    if (impl->failure == Fault::lostSignal)
        throw std::runtime_error("Lost completion signal");
#endif
}
Ticket Adapter::poll(NativeBuffer& output, Footprint fp, std::span<std::byte> pixels) {
    ++probe.polls;
    require(&output == impl->output && output.desc.size == fp.size, "Readback storage changed while pending");
    if (probe.failPoll)
        throw std::runtime_error("Lost during readback");
    const auto actual = probe.completion.value_or(impl->accepted);
    if (actual == impl->accepted)
        std::fill(pixels.begin(), pixels.end(), std::byte{0x46});
    return actual;
}
void Adapter::abandon() noexcept {
    ++probe.abandons;
    impl->output = nullptr;
}
void Adapter::close() noexcept {
    ++probe.closes;
    probe.aliveAtClose = probe.alive();
}
} // namespace engine::gpu::rhi

namespace {
struct Frame {
    Device& device;
    Image image = device.create(odd);
    Buffer output = device.create(BufferDesc{BufferUse::readback, 512 * 73});
    Buffer vertex = device.create(BufferDesc{BufferUse::vertex, 80});
    Buffer index = device.create(BufferDesc{BufferUse::index16, 6});
    Graphics program = device.create(layout);
    std::vector<std::byte> pixels = std::vector<std::byte>(508 * 73, poison);
    void release() {
        device.release(output);
        device.release(image);
        device.release(vertex);
        device.release(index);
        device.release(program);
    }
    void draw() { device.drawIndexed(program, vertex, 20, index, 3); }
    void record(bool enabled = true) {
        device.begin(enabled ? 9 : 4);
        const std::vector<std::byte> fill(512 * 73, poison);
        device.upload(output, fill);
        if (enabled) {
            device.upload(vertex, vertexBytes);
            device.upload(index, std::as_bytes(std::span(order)));
        }
        device.beginColor(image, clear);
        if (enabled)
            draw();
        device.endColor();
        device.copy(image, output);
    }
};

void descriptions() {
    Device device;
    require(device.name() == "recording fixture", "Wrong adapter");
    refused("empty vertex buffer", [&] { device.create(BufferDesc{BufferUse::vertex, 0}); });
    refused("odd index bytes", [&] { device.create(BufferDesc{BufferUse::index16, 3}); });
    refused("over budget", [&] { device.create(BufferDesc{BufferUse::readback, probe.limits.maxBufferBytes + 1}); });
    refused("unknown buffer usage", [&] { device.create(BufferDesc{BufferUse(77), 4}); });
    refused("empty fragment", [&] { device.create(GraphicsDesc{code, {}, 20, attributes}); });
    refused("zero program stride", [&] { device.create(GraphicsDesc{code, code, 0, attributes}); });
    refused("excessive stride", [&] { device.create(GraphicsDesc{code, code, 2052, attributes}); });
    refused("empty program", [&] { device.create(GraphicsDesc{{}, code, 20, attributes}); });
    refused("unaligned stride", [&] { device.create(GraphicsDesc{code, code, 19, attributes}); });
    refused("empty layout", [&] { device.create(GraphicsDesc{code, code, 20, {}}); });
    auto invalid = attributes;
    invalid[1].type = Attribute::Type(91);
    refused("unknown format", [&] { device.create(GraphicsDesc{code, code, 20, invalid}); });
    invalid[1] = {Attribute::Type::float3, 12};
    refused("crossing stride", [&] { device.create(GraphicsDesc{code, code, 20, invalid}); });
    invalid[1] = {Attribute::Type::float3, 2};
    refused("unaligned attribute", [&] { device.create(GraphicsDesc{code, code, 20, invalid}); });
    refused("zero dimensions", [&] { device.create(Extent{0, 73}); });
    probe.alignment = 0;
    refused("zero alignment", [&] { device.create(odd); });
    probe.alignment = 3;
    refused("non-power-of-two alignment", [&] { device.create(odd); });
    probe.alignment = 256;
    probe.limits.rgba8Samples = 0;
    refused("no format support", [&] { device.create(odd); });
    probe.limits.rgba8Samples = 4;
    refused("no single-sample support", [&] { device.create(odd); });
    probe.limits.rgba8Samples = 1;
    probe.limits.rgba8CopySource = false;
    refused("copy unavailable", [&] { device.create(odd); });
    probe.limits = {};
    refused("empty limits", [&] { device.create(odd); });
    require(!probe.creates && !probe.submits, "Bad description reached adapter");
}

void recordingFailures() {
    Device d;
    Frame f{d};
    probe.failDraw = true;
    fault("partial draw", [&] { f.record(); });
    refused("end after encoder failure", [&] { d.endColor(); });
    refused("submit after encoder failure", [&] { (void)d.submit(); });
    require(!probe.submits && d.state() == QueueState::idle, "Failed encoder not abandoned");
    probe.failDraw = false;
    // A validation refusal must not consume any of this exact nine-pin budget.
    d.begin(9);
    refused("short upload", [&] { d.upload(f.vertex, std::span(vertexBytes).first(79)); });
    const std::vector<std::byte> fill(512 * 73, poison);
    d.upload(f.output, fill);
    d.upload(f.vertex, vertexBytes);
    d.upload(f.index, std::as_bytes(std::span(order)));
    d.beginColor(f.image, clear);
    refused("zero count", [&] { d.drawIndexed(f.program, f.vertex, 20, f.index, 0); });
    f.draw();
    d.endColor();
    refused("wrong output", [&] { d.copy(f.image, f.vertex); });
    d.copy(f.image, f.output);
    auto ticket = d.submit();
    require(d.poll(ticket, f.pixels), "Healthy retry could not read back");
}

void initializedInputs() {
    Device d;
    Frame f{d};
    auto start = [&] { d.begin(16); };
    auto vertex = [&] { d.upload(f.vertex, vertexBytes); };
    auto index = [&] { d.upload(f.index, std::as_bytes(std::span(order))); };
    auto open = [&] { d.beginColor(f.image, clear); };
    start();
    open();
    refused("uninitialized buffers", [&] { f.draw(); });
    d.abandon();
    start();
    vertex();
    refused("second upload to one allocation", vertex);
    open();
    refused("uninitialized indices", [&] { f.draw(); });
    d.endColor();
    refused("upload after render", index);
    refused("second render on single-pass encoder", open);
    d.abandon();
    start();
    index();
    open();
    refused("abandoned vertex upload", [&] { f.draw(); });
    d.abandon();
    start();
    vertex();
    constexpr std::array<std::uint16_t, 3> beyond{1, 2, 4};
    d.upload(f.index, std::as_bytes(std::span(beyond)));
    open();
    refused("index outside vertex buffer", [&] { f.draw(); });
    d.abandon();
    require(!probe.submits, "Invalid input submitted");
    f.record();
    d.abandon();
}

void recording() {
    Device d;
    Frame f{d};
    refused("missing begin", [&] { d.beginColor(f.image, clear); });
    refused("idle submit", [&] { (void)d.submit(); });
    refused("idle poll", [&] { (void)d.poll({}, f.pixels); });
    probe.failBegin = true;
    fault("partial begin", [&] { d.begin(1); });
    require(d.state() == QueueState::idle && probe.abandons == 1, "Begin did not roll back");
    probe.failBegin = false;
    d.begin(0);
    refused("missing pin capacity", [&] { d.beginColor(f.image, clear); });
    d.abandon();
    const auto wrongVertex = d.create(BufferDesc{BufferUse::readback, 80});
    const auto partialVertex = d.create(BufferDesc{BufferUse::vertex, 79});
    const auto wrongOutput = d.create(BufferDesc{BufferUse::vertex, 512 * 73});
    d.begin(64);
    refused("second begin", [&] { d.begin(1); });
    refused("short upload", [&] { d.upload(f.vertex, std::span(vertexBytes).first(79)); });
    refused("end without color", [&] { d.endColor(); });
    refused("draw outside color", [&] { f.draw(); });
    refused("unwritten image", [&] { d.copy(f.image, f.output); });
    d.beginColor(f.image, clear);
    refused("nested color", [&] { d.beginColor(f.image, clear); });
    refused("upload during color", [&] { d.upload(f.vertex, vertexBytes); });
    refused("copy during color", [&] { d.copy(f.image, f.output); });
    refused("open pass submit", [&] { (void)d.submit(); });
    const auto draw = [&](Buffer v, std::uint32_t stride, Buffer i, std::uint32_t count) {
        d.drawIndexed(f.program, v, stride, i, count);
    };
    refused("index count includes padding", [&] { draw(f.vertex, 20, f.index, 4); });
    refused("zero count", [&] { draw(f.vertex, 20, f.index, 0); });
    refused("wrong stride", [&] { draw(f.vertex, 16, f.index, 3); });
    refused("zero stride", [&] { draw(f.vertex, 0, f.index, 3); });
    refused("vertex usage", [&] { draw(wrongVertex, 20, f.index, 3); });
    refused("partial vertex", [&] { draw(partialVertex, 20, f.index, 3); });
    refused("index usage", [&] { draw(f.vertex, 20, f.vertex, 3); });
    d.endColor();
    refused("unfulfilled copy", [&] { (void)d.submit(); });
    const auto smaller = d.create(BufferDesc{BufferUse::readback, 508 * 73});
    refused("tight GPU footprint", [&] { d.copy(f.image, smaller); });
    refused("wrong readback usage", [&] { d.copy(f.image, wrongOutput); });
    d.copy(f.image, f.output);
    refused("record after copy", [&] { d.beginColor(f.image, clear); });
    refused("duplicate copy", [&] { d.copy(f.image, f.output); });
    d.abandon();
    d.release(smaller);
    d.release(wrongVertex);
    d.release(partialVertex);
    d.release(wrongOutput);
    require(!probe.submits && d.state() == QueueState::idle, "Refused batch escaped");
    probe.commands.clear();
    f.record(false);
    const auto ticket = d.submit();
    require(probe.commands == std::vector<std::string_view>{"begin", "upload", "color", "end", "copy", "submit"},
            "Clear-only record changed");
    require(d.poll(ticket, f.pixels) && d.state() == QueueState::idle, "Recovery after abort failed");
}

void ownership() {
    Device a, b;
    Frame f{a}, g{b};
    const auto old = f.index;
    a.release(old);
    f.index = a.create(BufferDesc{BufferUse::index16, 6});
    require(old.id.slot == f.index.id.slot && old.id.generation != f.index.id.generation, "No slot reuse");
    a.begin(32);
    refused("foreign upload", [&] { a.upload(g.vertex, vertexBytes); });
    refused("stale upload", [&] { a.upload(old, std::as_bytes(std::span(order))); });
    refused("foreign target", [&] { a.beginColor(g.image, clear); });
    a.beginColor(f.image, clear);
    refused("stale indices", [&] { a.drawIndexed(f.program, f.vertex, 20, old, 3); });
    refused("foreign program", [&] { a.drawIndexed(g.program, f.vertex, 20, f.index, 3); });
    a.endColor();
    refused("foreign output", [&] { a.copy(f.image, g.output); });
    f.release();
    require(probe.alive() > 6, "Recording pins missing before abort");
    a.abandon();
    require(!probe.submits && probe.alive() == 6, "Abort failed to release original pins");
    g.release();
    require(!probe.alive(), "Foreign pins leaked");
}

void success() {
    Device d;
    Frame f{d};
    f.record();
    const auto t = d.submit();
    require(probe.commands == std::vector<std::string_view>{"begin", "upload", "upload", "upload", "color", "bind",
                                                            "vertices", "indices", "draw", "end", "copy", "submit"},
            "Indexed command order changed");
    require(t == probe.submitted && t.serial && t.domain == f.image.id.domain, "Submission ticket differs");
    f.release();
    require(probe.alive() == 6, "Transitive dependencies were not retained");
    refused("overlap", [&] { d.begin(1); });
    refused("duplicate submit", [&] { (void)d.submit(); });
    refused("wrong current ticket", [&] { (void)d.poll({t.domain, t.serial + 1}, f.pixels); });
    refused("foreign caller ticket", [&] {
        (void)d.poll({{t.domain.device + 1, t.domain.epoch}, t.serial}, f.pixels);
    });
    refused("wrong readback size", [&] { (void)d.poll(t, std::span(f.pixels).first(10)); });
    probe.completion = Ticket{};
    require(!d.poll(t, f.pixels) && std::ranges::all_of(f.pixels, [](auto b) { return b == poison; }),
            "Pending touched memory");
    d.abandon();
    require(probe.alive() == 6 && d.state() == QueueState::submitted, "Accepted work abandoned");
    probe.completion.reset();
    auto destination = f.pixels;
    require(d.poll(t, destination) && std::ranges::all_of(destination, [](auto b) { return b == std::byte{0x46}; }) &&
                f.pixels.front() == poison,
            "Readback used wrong destination");
    require(!probe.alive() && d.state() == QueueState::idle, "Completed pins not retired");
    refused("duplicate completion", [&] { (void)d.poll(t, destination); });
    Frame next{d};
    next.record();
    const auto current = d.submit();
    require(current.serial > t.serial, "Serial did not advance");
    refused("late caller", [&] { (void)d.poll(t, next.pixels); });
    require(d.poll(current, next.pixels), "Correct ticket rejected after stale caller");
}

void quarantined(Device& d, Frame& f) {
    require(d.state() == QueueState::uncertain, "Lost queue did not enter quarantine");
    const auto ticket = probe.submitted;
    probe.failPoll = false;
    probe.completion = ticket;
    d.abandon();
    refused("begin after loss", [&] { d.begin(1); });
    refused("buffer creation after loss", [&] { (void)d.create(BufferDesc{BufferUse::vertex, 80}); });
    refused("target creation after loss", [&] { (void)d.create(odd); });
    refused("pipeline creation after loss", [&] { (void)d.create(layout); });
    refused("late completion after loss", [&] { (void)d.poll(ticket, f.pixels); });
    require(d.state() == QueueState::uncertain && probe.alive() == 6, "Uncertain work recycled");
}

enum class Completion { previous, foreign, future, lost, malformedPending };
void badCompletion(Completion mode) {
    {
        Device d;
        Frame f{d};
        f.record();
        const auto first = d.submit();
        require(d.poll(first, f.pixels), "First submission");
        f.record();
        const auto second = d.submit();
        f.release();
        switch (mode) {
        case Completion::previous:
            probe.completion = first;
            break;
        case Completion::foreign:
            probe.completion = Ticket{{second.domain.device + 1, second.domain.epoch}, second.serial};
            break;
        case Completion::future:
            probe.completion = Ticket{second.domain, second.serial + 1};
            break;
        case Completion::lost:
            probe.failPoll = true;
            break;
        case Completion::malformedPending:
            probe.completion = Ticket{second.domain, 0};
            break;
        }
        fault(mode == Completion::malformedPending ? "malformed pending ticket" : "actual adapter completion",
              [&] { (void)d.poll(second, f.pixels); });
        quarantined(d, f);
    }
    require(probe.aliveAtClose == 6 && !probe.alive(), "Queue did not close before retiring pins");
}

#ifdef RHI_TEST_FAILURES
void submitFailure(Fault mode) {
    {
        Device d(mode);
        Frame f{d};
        f.record();
        f.release();
        fault("accepted prefix", [&] { (void)d.submit(); });
        require(probe.submits == 1 && probe.submitted.serial != 0, "No actual submission");
        require(probe.acceptedCommands == (mode == Fault::afterUpload ? 2 : probe.commands.size()),
                "Wrong accepted prefix");
        quarantined(d, f);
    }
    require(probe.aliveAtClose == 6 && !probe.alive(), "Fault pins released before close or leaked");
}
#endif

template <class Run> void scenario(Run run) {
    probe = {};
    run();
    require(!probe.alive(), "Scenario leaked resources");
}
} // namespace

int main() try {
    scenario(descriptions);
    scenario(recordingFailures);
    scenario(initializedInputs);
    scenario(recording);
    scenario(ownership);
    scenario(success);
    for (auto mode : {Completion::previous, Completion::foreign, Completion::future, Completion::lost,
                      Completion::malformedPending})
        scenario([&] { badCompletion(mode); });
#ifdef RHI_TEST_FAILURES
    scenario([] { fault("partial construction", [] { Device partial(Fault::partialCreation); }); });
    for (auto mode : {Fault::afterUpload, Fault::lostSignal})
        scenario([&] { submitFailure(mode); });
#endif
    std::cout << checks << " indexed recording checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
