// SPDX-License-Identifier: MIT
#include "witness.hpp"
#include <emscripten/em_js.h>

EM_JS_DEPS(witness, "$WebGPU");
// A new device needs a new adapter. The host page supplies both.
EM_JS(void, witness_watch, (), { Module.witness ??= watchWebGPU(WebGPU.Internals); });
EM_JS(int, witness_size, (), { return Module.witness.size(); });
EM_JS(void, witness_take, (double* target), { Module.witness.take(HEAPF64.subarray(target >> 3)); });
EM_JS(void, witness_mark, (int value), { Module.witness.mark(value); });
EM_JS(double, witness_number, (int object), { return Module.witness.number(object); });
EM_JS(void, witness_hold, (), { Module.witness.hold(); });
EM_JS(void, witness_open, (int count), { Module.witness.open(count); });
EM_JS(void, witness_lose, (), { Module.witness.lose(); });
EM_JS(int, witness_ready, (), { return Module.witness.ready(); });
EM_JS(void, witness_renew, (), {
    Module.witness.renew(async () => {
        Module.preinitializedWebGPUDevice = await Module.renewWebGPUDevice();
        WebGPU.preinitializedDeviceId = undefined;
    });
});

namespace hardware::witness {
void watch() { witness_watch(); }
std::vector<Event> take() {
    constexpr std::size_t fields = 9;
    std::vector<double> data(std::size_t(witness_size()) * fields);
    witness_take(data.data());
    std::vector<Event> events;
    for (std::size_t i = 0; i < data.size(); i += fields) {
        const auto* v = &data[i];
        const auto whole = [&](std::size_t field) { return std::uint64_t(v[field]); };
        events.push_back({Event::Kind(whole(0)), whole(1), whole(2), whole(3), Word(whole(4)), Word(whole(5)),
                          unsigned(whole(6)), unsigned(whole(7)), unsigned(whole(8))});
    }
    return events;
}
void mark(unsigned value) { witness_mark(int(value)); }
std::uint64_t number(std::uint64_t native) { return std::uint64_t(witness_number(int(native))); }
void hold() { witness_hold(); }
void open(unsigned gates) { witness_open(int(gates)); }
void lose() { witness_lose(); }
void renew() { witness_renew(); }
bool ready() { return witness_ready() != 0; }
int messages() { return -1; } // The page fails on every uncaptured error.
} // namespace hardware::witness
