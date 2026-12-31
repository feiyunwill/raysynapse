// SPDX-License-Identifier: MIT
#include "../../transport.hpp"
#include "../../passes/view-plan.hpp"
#include <iostream>

namespace {
using namespace engine::gpu;
namespace view = passes::view;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

// Draws 0 to 4: plain, glass, skin, a host shader that looks behind it, and glass with a host shader without lobes.
struct Fixture {
    engine::render::Scene scene;
    detail::ViewPacket packet;
    Effects effects;
    std::vector<uint8_t> seeing{1, 0}, lobed{0, 0};
    view::Programs has{2, lobed, seeing, true};
    unsigned asked = 0;

    Fixture() {
        scene.materials.resize(5);
        scene.materials[1].lobes.transmission = 1;
        scene.materials[2].lobes.scatter = 1;
        scene.materials[3].shader = 0;
        scene.materials[4].shader = 1;
        scene.materials[4].lobes.transmission = 1;
        for (unsigned i = 0; i < 5; ++i)
            scene.draws.push_back({.material = i});
        packet.temporal.width = 640;
        packet.temporal.height = 360;
    }
    view::Surfaces surfaces(std::vector<unsigned> opaque, std::vector<unsigned> blended = {}, bool fits = true) {
        packet.opaque = opaque;
        packet.transparent = blended;
        asked = 0;
        return view::surfaces(scene, packet.opaque, packet, effects, has, [&] { return ++asked, fits; });
    }
};

void surfaces() {
    Fixture f;
    auto s = f.surfaces({0});
    require(!s.copies.first && s.scatter == ScatterMode::none && !f.asked, "A plain view asks for a copy or a blur");
    s = f.surfaces({0, 1});
    require(s.copies.first && !s.copies.distance && s.route.lobed(s.route.program(f.scene.materials[1])), "Glass has no copy");
    s = f.surfaces({0, 3}, {1});
    require(s.copies.distance && s.copies.blendedGlass && s.copies.again(true, false), "Blended glass misses the readers behind it");
    require(!f.surfaces({4}).copies.first, "A host shader without lobes asks for a copy");

    require(f.surfaces({2}).scatter == ScatterMode::blur && f.asked == 1, "Skin has no blur");
    require(f.surfaces({2}, {}, false).scatter == ScatterMode::edge && f.asked == 1, "A refused blur leaves no edge");

    // The view of layers shows no light, so nothing behind a surface matters.
    f.effects.finish.debug = Finish::layers;
    s = f.surfaces({1, 2, 3});
    require(s.inspect && !s.copies.first && s.scatter == ScatterMode::edge && !f.asked, "The layers view copies or blurs");
    f.effects = {};

    // Without a program for lobes, or with them off, glass and skin are plain surfaces. A shader still looks behind.
    const auto plain = [&](const char* message) {
        s = f.surfaces({2, 3}, {1});
        require(s.copies.first && s.copies.distance && !s.copies.blendedGlass && !s.copies.again(true, false) &&
                    s.scatter == ScatterMode::none && !f.asked && !f.surfaces({1, 2}).copies.first, message);
    };
    f.effects.disableLobes = true;
    plain("Effects::disableLobes leaves lobes");
    f.effects = {};
    f.has.lobes = -1;
    plain("Lobes without a program ask for work");
}
} // namespace

int main() try {
    surfaces();
    std::cout << "View plan: passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
