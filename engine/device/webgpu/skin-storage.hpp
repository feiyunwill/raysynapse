// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::webgpu {

// Each group captures all five buffers. Build every changed binding before
// retiring the first old buffer. A direct output belongs to the scene and
// stays unchanged. Native wrappers release discarded group handles on exit.
template<class Buffer, class Group>
struct SkinStorage {
    struct Set {
        Buffer profile, palette, source, influences, output;
    } current;
    std::vector<Group> groups;

    template<class Allocate, class Bind, class Retire>
    void replace(std::size_t count, bool rebind, Allocate allocate, Bind bind, Retire retire) {
        auto next = current;
        std::vector<Group> staged;
        const auto release = [&](const Set& unused, const Set& kept) {
            for (auto member : {&Set::profile, &Set::palette, &Set::source, &Set::influences, &Set::output})
                if ((unused.*member).Get() != (kept.*member).Get())
                    retire(unused.*member);
        };
        try {
            if (rebind)
                allocate(next);
            else
                staged = groups;
            staged.reserve(count);
            while (staged.size() < count) {
                auto group = bind(next, staged.size());
                if (!group)
                    throw std::runtime_error("WebGPU skinning binding failed");
                staged.push_back(std::move(group));
            }
        } catch (...) {
            release(next, current);
            throw;
        }
        std::swap(current, next);
        groups.swap(staged);
        release(next, current);
    }
};

} // namespace engine::webgpu
