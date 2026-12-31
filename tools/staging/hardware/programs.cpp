// SPDX-License-Identifier: MIT
#include "programs.hpp"
#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace hardware::programs {
namespace {
// CRC-32 of the bytes that the device received. The runner compares it with the file.
std::string digest(std::span<const std::byte> bytes) {
    std::uint32_t sum = ~0u;
    for (auto byte : bytes) {
        sum ^= std::uint32_t(byte);
        for (int i = 0; i < 8; ++i) sum = sum >> 1 ^ (sum & 1 ? 0xedb88320u : 0);
    }
    std::ostringstream text;
    text << std::hex << ~sum;
    return text.str();
}
std::vector<std::byte> read(const std::string& path, const std::string& name) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("Missing program " + name);
    std::vector<std::byte> bytes(std::size_t(input.tellg()));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
    return bytes;
}
// Everything that the fragment program reads has to come out of the vertex program in the same place.
bool feeds(const Program& vertex, const Program& fragment) {
    return std::ranges::all_of(fragment.inputs, [&](const Link& in) {
        return std::ranges::any_of(vertex.outputs, [&](const Link& out) {
            return out.name == in.name && out.location == in.location && out.number == in.number && (out.components & in.components) == in.components;
        });
    });
}
} // namespace

void createAll(const std::string& folder, const std::string& list, const std::string& narrow) {
    const auto factory = Factory::open();
    std::cout << "Hardware adapter " << factory->adapter() << '\n';
    std::vector<Program> programs;
    std::ifstream names(list);
    if (!names) throw std::runtime_error("Missing list " + list);
    for (std::string name; names >> name;) {
        Program program{name, read(folder + "/" + name, name), {}, {}, {}, {}};
        try {
            factory->inspect(program);
        } catch (const std::exception& error) {
            throw std::runtime_error("Damaged program " + name + ": " + error.what());
        }
        if (name == narrow) {
            if (program.slots.empty()) throw std::runtime_error("No binding to leave out of " + name);
            program.slots.pop_back();
        }
        programs.push_back(std::move(program));
    }
    // Compilers take most of the time, and both devices allow creation from several threads.
    std::vector<std::string> partners(programs.size()), refusals(programs.size());
    std::atomic<std::size_t> next = 0;
    const auto work = [&] {
        for (std::size_t i; (i = next++) < programs.size();) try {
            const Program &program = programs[i], *first = &program, *fragment = nullptr;
            if (program.stage == Stage::fragment) {
                fragment = &program;
                first = nullptr;
                // The vertex program with the least that is not read.
                for (const auto& vertex : programs)
                    if (vertex.stage == Stage::vertex && feeds(vertex, program) && (!first || vertex.outputs.size() < first->outputs.size())) first = &vertex;
                if (!first) throw std::runtime_error("no listed vertex program feeds it");
                partners[i] = " with " + first->name;
            }
            factory->create(*first, fragment);
        } catch (const std::exception& error) {
            refusals[i] = error.what();
        }
    };
    {
        std::vector<std::jthread> threads;
        for (int i = 0; i < 4; ++i) threads.emplace_back(work);
    }
    std::map<Stage, unsigned> made;
    unsigned refused = 0;
    for (std::size_t i = 0; i < programs.size(); ++i) {
        const auto& program = programs[i];
        if (!refusals[i].empty()) {
            std::cerr << "Refused program " << program.name << ": " << refusals[i] << '\n';
            ++refused;
            continue;
        }
        constexpr const char* stages[]{"compute", "vertex", "fragment"};
        std::cout << "Program " << program.name << ' ' << digest(program.bytes) << ' ' << stages[unsigned(program.stage)] << ' ' << program.slots.size()
                  << " bindings" << partners[i] << '\n';
        for (const auto& slot : program.slots)
            std::cout << "Binding " << program.name << ' ' << slot.set << ' ' << slot.binding << ' ' << slot.type << ' ' << slot.count << '\n';
        ++made[program.stage];
    }
    if (refused) throw std::runtime_error("The device refused " + std::to_string(refused) + " of " + std::to_string(programs.size()) + " programs");
    std::cout << "Created " << programs.size() << " programs, " << made[Stage::compute] << " compute, " << made[Stage::vertex] << " vertex, "
              << made[Stage::fragment] << " fragment\n";
}
} // namespace hardware::programs
