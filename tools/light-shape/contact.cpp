// SPDX-License-Identifier: MIT
#include <cstdio>
#include <vector>
#include "contact-cpu.hpp"

int main() {
    std::vector<unsigned> words(65536 + 64);
    GlobalParams_0 buffers{{words.data(), words.size()}};
    ComputeVaryingInput groups{{0, 0, 0}, {1, 1, 1}};
    checkWalk(&groups, nullptr, &buffers);
    std::printf("contact: %u mismatches\n", words.front());
    return words.front() != 0;
}
