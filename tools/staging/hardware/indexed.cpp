// SPDX-License-Identifier: MIT
#include "../../../engine/device/rhi/device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#include <chrono>
#include <thread>
#endif

namespace {
using namespace engine::gpu::rhi;

std::vector<std::byte> read(const char* name) {
    std::ifstream input(std::string("shaders/") + name, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (size <= 0 || size > 1'048'576) throw std::runtime_error(std::string("Bad program ") + name);
    std::vector<std::byte> code(static_cast<std::size_t>(size));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(code.data()), size)) throw std::runtime_error("Incomplete program");
    return code;
}

struct Vertex { float x, y, red, green, blue; };
static_assert(sizeof(Vertex) == 20);
constexpr std::array geometry{
    Vertex{4, 4, 1, 1, 1}, Vertex{-0.75f, -0.75f, 1, 0, 0},
    Vertex{0, 0.75f, 0, 1, 0}, Vertex{0.75f, -0.75f, 0, 0, 1},
};
constexpr std::array<std::uint16_t, 3> order{1, 2, 3};
constexpr std::array attributes{Attribute{Attribute::Type::float2, 0}, Attribute{Attribute::Type::float3, 8}};
constexpr Color clear{8.0f / 255, 16.0f / 255, 32.0f / 255, 64.0f / 255};
struct Case { Extent size; bool draw; const char* file; };
constexpr std::array cases{
    Case{{127, 73}, true, "odd.rgba"},
    Case{{127, 73}, false, "clear.rgba"},
    Case{{64, 64}, true, "even.rgba"},
    Case{{127, 73}, true, "repeat.rgba"},
};

void compare(Case test, std::span<const std::byte> pixels) {
    const auto [width, height] = test.size;
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            const double nx = (2.0 * x + 1) / width - 1;
            const double ny = 1 - (2.0 * y + 1) / height;
            const double g = (ny + 0.75) / 1.5;
            const double b = (1 - g + nx / 0.75) * 0.5;
            const double r = 1 - b - g;
            const double edge = std::min({r, g, b});
            const auto offset = 4 * (y * width + x);
            const auto alpha = std::to_integer<int>(pixels[offset + 3]);
            if (alpha != 64 && alpha != 192) throw std::runtime_error("Unexpected alpha or incomplete readback");
            if (test.draw && std::abs(edge) < 0.0002) continue;
            const bool inside = test.draw && edge > 0;
            const std::array<int, 4> expected = inside
                ? std::array<int, 4>{int(std::round(r * 255)), int(std::round(g * 255)), int(std::round(b * 255)), 192}
                : std::array<int, 4>{8, 16, 32, 64};
            for (std::size_t k = 0; k < expected.size(); ++k) {
                const auto actual = std::to_integer<int>(pixels[offset + k]);
                if (std::abs(actual - expected[k]) > (inside && k < 3 ? 1 : 0))
                    throw std::runtime_error(std::string(test.file) + " unexpected pixel at " + std::to_string(x)
                        + "," + std::to_string(y) + " channel " + std::to_string(k) + " got "
                        + std::to_string(actual) + " expected " + std::to_string(expected[k]));
            }
        }
    }
}

class Example {
    Device device;
    Graphics graphics;
    Ticket ticket{};
    std::size_t index = 0;
    std::vector<std::byte> pixels, initial;

    void start(Case test) {
        const auto layout = device.footprint(test.size);
        const auto image = device.create(test.size);
        const auto output = device.create(BufferDesc{BufferUse::readback, layout.size});
        pixels.assign(std::size_t(layout.rowBytes) * test.size.height, std::byte{0x5a});
        std::vector<std::byte> poison(static_cast<std::size_t>(layout.size), std::byte{0xcd});
        const auto vertices = std::as_bytes(std::span(geometry));
        const auto indices = std::as_bytes(std::span(order));
        Buffer vb{}, ib{};
        if (test.draw) {
            vb = device.create(BufferDesc{BufferUse::vertex, vertices.size()});
            ib = device.create(BufferDesc{BufferUse::index16, indices.size()});
        }

        device.begin(test.draw ? 9 : 4);
        device.upload(output, poison);
        if (test.draw) {
            device.upload(vb, vertices);
            device.upload(ib, indices);
        }
        device.beginColor(image, clear);
        if (test.draw)
            device.drawIndexed(graphics, vb, sizeof(Vertex), ib, static_cast<std::uint32_t>(order.size()));
        device.endColor();
        device.copy(image, output);
        ticket = device.submit();
        device.release(output);
        device.release(image);
        if (test.draw) {
            device.release(vb);
            device.release(ib);
        }
        if (index + 1 == cases.size()) device.release(graphics);
    }

  public:
#ifdef RHI_TEST_FAILURES
    explicit Example(Fault fault = Fault::none) : device(fault) {
#else
    Example() {
#endif
        const auto vs = read(RHI_VS), fs = read(RHI_PS);
        graphics = device.create(GraphicsDesc{vs, fs, sizeof(Vertex), attributes});
        std::cout << "Hardware adapter " << device.name() << '\n';
    }

    bool step() {
        if (index == cases.size()) return true;
        const auto test = cases[index];
        if (!ticket.serial) start(test);
        if (!device.poll(ticket, pixels)) {
            if (!std::all_of(pixels.begin(), pixels.end(), [](auto c){ return c == std::byte{0x5a}; }))
                throw std::runtime_error("Pending readback modified the destination");
            return false;
        }
        ticket = {};
        compare(test, pixels);
        if (!index) initial = pixels;
        if (index + 1 == cases.size() && initial != pixels) throw std::runtime_error("Repeat image changed");
        std::ofstream output(test.file, std::ios::binary);
        output.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
        output.close();
        if (!output) throw std::runtime_error("Cannot save readback");
        std::cout << test.file << " checked " << test.size.width << " x " << test.size.height << '\n';
        return ++index == cases.size();
    }

#ifdef RHI_TEST_FAILURES
    void confirmQuarantine() {
        if (device.state() != QueueState::uncertain) throw std::logic_error("Lost pending work");
        device.abandon();
        if (device.state() != QueueState::uncertain) throw std::logic_error("Recycled uncertain work");
        try {
            device.begin(1);
        } catch (const std::logic_error&) {
            return;
        }
        throw std::runtime_error("Accepted a new recording on a lost queue");
    }
#endif
};

#ifdef RHI_TEST_FAILURES
void exerciseFailures() {
    bool partial = false;
    try {
        Example creation(Fault::partialCreation);
    } catch (const std::runtime_error& error) {
        if (!std::string_view(error.what()).starts_with("Injected ")) throw;
        partial = true;
    }
    if (!partial) throw std::runtime_error("Missing failure at partial creation");
    const auto inject = [](Fault fault) {
        Example recording(fault);
        try {
            (void)recording.step();
        } catch (const std::runtime_error& error) {
            if (!std::string_view(error.what()).starts_with("Injected ")) throw;
            recording.confirmQuarantine();
            return;
        }
        throw std::runtime_error("Missing failure after submission");
    };
    inject(Fault::lostSignal);
#ifdef __EMSCRIPTEN__
    inject(Fault::afterUpload);
#endif
    std::cout << "Injected failures recovered\n";
}
#endif
} // namespace

#ifdef __EMSCRIPTEN__
extern "C" EMSCRIPTEN_KEEPALIVE int hardware_step() {
    static std::unique_ptr<Example> app;
    try {
        if (!app) {
#ifdef RHI_TEST_FAILURES
            exerciseFailures();
#endif
            app = std::make_unique<Example>();
        }
        if (!app->step()) return 0;
        app.reset();
        return 1;
    } catch (const std::exception& error) {
        app.reset();
        std::cerr << error.what() << '\n';
        return -1;
    }
}
#else
int main() try {
#ifdef RHI_TEST_FAILURES
    exerciseFailures();
#endif
    Example app;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!app.step()) {
        if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("Readback timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
#endif
