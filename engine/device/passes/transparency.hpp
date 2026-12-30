// SPDX-License-Identifier: MIT
#pragma once

#include "mixed.hpp"
#include <bit>
#include <limits>
#include <utility>
#include <vector>

namespace engine::gpu::passes::transparency {

using Draws = std::span<const unsigned>;

// Scratch capacity survives a retry. The contents belong to exactly one view,
// even if recording that view throws before the last transparent draw.
struct Lists {
    std::vector<unsigned> glass, readers, skin;
    std::uint64_t turn = 0;

    void begin() {
        glass.clear();
        readers.clear();
        skin.clear();
        ++turn;
    }

    // Opaque draws after the snapshot invalidate any smoke depth layer.
    // A copy requested by blended surfaces alone does not.
    [[nodiscard]] bool writesDepth() const noexcept { return !readers.empty() || !glass.empty(); }

    // An opaque host shader reading the background draws after the first
    // snapshot. A transmissive variant belongs with the later glass instead.
    bool holdReader(Draws run, int shader, const render::Scene& scene, const detail::LobeRoute& route,
                    std::span<const std::uint8_t> seeing) {
        if (!detail::seesBehind(seeing, route.host(shader)))
            return false;
        detail::holdLobes(run, scene, route.lobed(shader) ? &glass : nullptr, nullptr,
                          [&](Draws ids) { readers.insert(readers.end(), ids.begin(), ids.end()); });
        return true;
    }

    // For a backend that prepares complete lists before opening the camera
    // pass, retain the same priority and the original order within each list.
    Draws partition(Draws opaque, std::vector<unsigned>& solids, const render::Scene& scene,
                    const detail::LobeRoute& route, std::span<const std::uint8_t> seeing,
                    bool lobes, bool copy, bool blur) {
        if (!copy && !blur)
            return opaque;
        solids.clear();
        for (auto id : opaque) {
            const auto& m = scene.materials.at(scene.draws.at(id).material);
            if (lobes && detail::transmissive(m, route))
                glass.push_back(id);
            else if (detail::seesBehind(seeing, m.shader))
                readers.push_back(id);
            else if (blur && m.shader < 0 && m.lobes.scatter > 0)
                skin.push_back(id);
            else
                solids.push_back(id);
        }
        return solids;
    }

    // Jobs are sorted far to near. Keep intervening smoke with the blended
    // draws. Only smoke behind every reader belongs in the opaque snapshot.
    template<class Jobs, class Distance>
    [[nodiscard]] std::size_t beforeCopy(mixed::Copies copies, const Jobs& jobs, Draws blended,
                                         const render::Scene& scene, std::span<const std::uint8_t> seeing,
                                         Distance distance) const {
        if (!copies.first || (glass.empty() && !copies.distance))
            return 0;
        float nearest = std::numeric_limits<float>::max();
        const auto reach = [&](unsigned id) { nearest = (std::min)(nearest, distance(id)); };
        std::ranges::for_each(glass, reach);
        std::ranges::for_each(readers, reach);
        if (copies.blendedDistance)
            for (const auto id : blended)
                if (detail::seesBehind(seeing, scene.materials.at(scene.draws.at(id).material).shader))
                    reach(id);
        std::size_t count = 0;
        while (count < jobs.size() && jobs[count].distance > nearest)
            ++count;
        return count;
    }
};

// The first draw resolves the opaque scene. Every reduction reads the
// preceding level only up to the last texel the camera actually wrote.
// On a sub-viewport, round up at odd edges but never exceed mip storage.
struct Level {
    unsigned index;
    rhi::Extent extent;
    std::uint32_t last;
    bool paired;
};

class Pyramid {
    rhi::Extent storage;
    std::size_t count;

  public:
    const rhi::Extent viewport;
    const bool paired;

    Pyramid(rhi::Extent allocation, rhi::Extent active, std::size_t levels, rhi::Extent motion = {})
        : storage(allocation), count(levels), viewport(active), paired(motion == storage) {
        const auto largest = (std::max)(storage.width, storage.height);
        if (!active.width || !active.height || active.width > storage.width || active.height > storage.height ||
            largest > 65536 || count != std::size_t(std::bit_width(largest)))
            throw std::invalid_argument("Invalid scene copy viewport or mip chain");
        if (motion != rhi::Extent{} && !paired && motion != viewport)
            throw std::invalid_argument("Mismatched transmission motion extent");
    }

    template<class Run>
    void record(Run run) const {
        auto source = viewport;
        for (unsigned i = 0; i < count; ++i) {
            const auto next = [&](unsigned size, unsigned full) {
                return i ? (std::min)((size + 1) / 2, (std::max)(1u, full >> i)) : size;
            };
            const rhi::Extent output{next(source.width, storage.width), next(source.height, storage.height)};
            const auto last = (source.width - 1) | ((source.height - 1) << 16);
            run(Level{i, output, last, !i && paired});
            source = output;
        }
    }
};

struct Binding {
    unsigned slot;
    mixed::Image source, color, distance;
    bool operator==(const Binding&) const = default;
};

enum class Version { opaque, afterReaders };

// A copy ends a writable scene scope. Each later draw names the version it
// consumes. Never reuse the first version after a background reader wrote
// opaque color if glass or blended readers follow.
class Sequence {
    const Lists& lists;
    std::uint64_t turn;
    mixed::Copies copies;
    bool started = false;

  public:
    const bool twice;
    Sequence(const Sequence&) = delete;
    Sequence& operator=(const Sequence&) = delete;

    Sequence(mixed::Copies work, const Lists& held)
        : lists(held), turn(lists.turn), copies(work),
          twice(work.again(!held.readers.empty(), !held.glass.empty())) {
        if (!turn || (!work.first && (!held.glass.empty() || !held.readers.empty())) ||
            (!work.distance && !held.readers.empty()))
            throw std::invalid_argument("Opaque readers require a scene snapshot");
    }

    template<class Current, class Copy, class Readers, class Glass>
    void record(const mixed::Camera& camera, Current current, Copy copy, Readers readers, Glass glass) {
        if (std::exchange(started, true) || turn != lists.turn)
            throw std::logic_error("Stale transmission attempt");
        if (!copies.first)
            return;
        const Binding first = current();
        camera.checkSnapshot(first.slot, first.source, first.color, first.distance);
        if (copies.distance && !first.distance)
            throw std::invalid_argument("Missing background distance image");
        const auto check = [&] {
            if (lists.turn != turn || current() != first)
                throw std::logic_error("Transmission bindings changed during recording");
        };
        copy(Version::opaque, copies.distance);
        if (!lists.readers.empty()) {
            check();
            readers(Draws(lists.readers), Version::opaque);
        }
        if (twice) {
            check();
            copy(Version::afterReaders, copies.distance);
        }
        if (!lists.glass.empty()) {
            check();
            glass(Draws(lists.glass), twice ? Version::afterReaders : Version::opaque);
        }
        check();
    }
};
} // namespace engine::gpu::passes::transparency
