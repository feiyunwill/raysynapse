// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// Compiled programs of any origin. What each one needs is read from its own bytes, never from a table of names.
namespace hardware::programs {
enum class Stage { compute, vertex, fragment };
enum class Number { real, integer, natural };
struct Link { // One value between two stages, or into the first or out of the last one.
    std::string name; // Empty where the format has no names.
    unsigned location = 0, components = 0; // A mask of the components.
    Number number{};
    bool operator==(const Link&) const = default;
};
struct Slot {
    unsigned set, binding, type, count;
    bool operator==(const Slot&) const = default;
};
struct Program {
    std::string name;
    std::vector<std::byte> bytes;
    Stage stage{};
    std::vector<Link> inputs, outputs;
    std::vector<Slot> slots;
    bool depth = false; // The fragment program writes depth.
};

class Factory {
  public:
    static std::unique_ptr<Factory> open();
    virtual ~Factory() = default;
    [[nodiscard]] virtual std::string adapter() const = 0;
    // Reads what the program declares. Throws where the bytes are not one complete program.
    virtual void inspect(Program&) const = 0;
    // Throws where the device refuses. A vertex program can stand alone.
    virtual void create(const Program& first, const Program* fragment) = 0;
};

// Every listed file of the folder. The list holds one name on a line. The program `narrow` gets a layout without its last
// binding, which a device that checks has to refuse.
void createAll(const std::string& folder, const std::string& list, const std::string& narrow);
} // namespace hardware::programs
