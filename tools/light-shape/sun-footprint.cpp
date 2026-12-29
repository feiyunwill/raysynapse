// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include "sun-footprint-cpu.hpp"

int main() {
    unsigned failures = 0;
    auto run = [&](float flags, float width, float height, float displayWidth, float displayHeight, float x, float y) {
        float data[] = {flags, width, height, displayWidth, displayHeight, -1, -1};
        GlobalParams_0 buffers{{data, 7}};
        ComputeVaryingInput groups{{0, 0, 0}, {1, 1, 1}};
        checkFootprint(&groups, nullptr, &buffers);
        if (!(std::abs(data[5] - x) <= 1e-6f && std::abs(data[6] - y) <= 1e-6f)) {
            std::printf("sun footprint at %g, %gx%g to %gx%g gave %g,%g expected %g,%g\n", flags, width, height,
                        displayWidth, displayHeight, data[5], data[6], x, y);
            ++failures;
        }
    };
    // These flags have no reconstruction. The spare sizes may hold unrelated data.
    for (unsigned flags = 0; flags < 4; ++flags)
        run(float(flags), 640, 360, 1280, 720, 1, 1);
    // Both history layouts, with and without the two low bits.
    for (unsigned flags : {4u, 7u, 12u, 15u, 20u, 23u, 28u, 31u}) {
        const float mode = float(flags);
        run(mode, 1920, 1080, 1920, 1080, 1, 1);
        run(mode, 640, 360, 1280, 720, .5f, .5f);
        run(mode, 1287, 724, 1920, 1080, 1287.f / 1920, 724.f / 1080);
        run(mode, 537, 403, 801, 601, 537.f / 801, 403.f / 601);
        run(mode, 1920, 360, 1280, 720, 1, 1);
        run(mode, 320, 960, 1280, 720, 1, 1);
        run(mode, 320, 180, 0, 0, 1, 1);
        run(mode, 320, 180, 640, 0, 1, 1);
        run(mode, 0, 180, 640, 360, 1, 1);
        run(mode, 320, 0, 640, 360, 1, 1);
        run(mode, 1, 180, 640, 360, 1, 1);
        run(mode, 320, 1, 640, 360, 1, 1);
    }
    std::printf("sun footprint mismatches: %u\n", failures);
    return failures != 0;
}
