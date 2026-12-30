// SPDX-License-Identifier: MIT
#pragma once

#include "../rhi/types.hpp"
#include "../../render/bindings.hpp"
#include "../../render/frame.hpp"
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace engine::gpu::passes::stream {

// Published element counts. An edit may have invalidated all previous host spans.
struct Resident {
    std::size_t vertices, indices, draws, materials, textures;
};

// Preserve the published prefix before applying patches. Spare capacity is
// never copied. The adapter chooses placement and retires the prior allocation
// after this copy and every earlier reader have completed.
struct Growth {
    bool replace;
    std::uint64_t preserve;
};
[[nodiscard]] Growth growth(std::uint64_t used, std::uint64_t needed, std::uint64_t capacity);

// The patch owns its normalized rows and replacement flags. It borrows no
// source bytes. Deferred copies must take their own snapshot before edit returns.
class Edit {
  public:
    using Range = render::SceneEdit::Range;
    Edit(const render::Scene& scene, const render::SceneEdit& change, Resident before);

    std::vector<Range> vertices, indices;
    std::uint64_t vertexBytes{}, indexBytes{}; // Whole published buffers after the edit.
    std::uint64_t vertexRows{}, indexRows{};   // Distinct rows copied by this edit.

    [[nodiscard]] bool replaced(unsigned texture) const;
    template<class Maps>
    [[nodiscard]] bool dirty(std::size_t row, std::span<const std::type_identity_t<Maps>> before,
                             const Maps& after) const {
        bool changed = row >= before.size() || before[row] != after;
        for (const auto id : after)
            changed |= replaced(id);
        return changed;
    }

  private:
    std::size_t textures{};
    std::vector<std::uint8_t> touched;
};

// Borrow only for the current upload. SkinUpload owns the deformation history
// and is committed by the owner after queue acceptance, never by preparation.
// Live instance storage can be larger than the draw prefix (e.g. spare rows).
template<class Skin>
struct Frame {
    typename Skin::Ranges skin;
    std::span<const render::Instance> instances;

    Frame(const Skin& source, std::span<const render::Instance> values, std::size_t draws,
          std::uint64_t vertexCapacity, std::uint64_t instanceCapacity, bool skipSkin = false)
        : instances(values) {
        if (values.size() != draws)
            throw std::invalid_argument("Unexpected scene instance count");
        if (draws > instanceCapacity / sizeof(render::Instance))
            throw std::length_error("Scene instances exceed the upload buffer");
        if (skipSkin)
            return;
        skin = source.ranges();
        for (const auto& range : skin)
            if (!rhi::ByteRange{range.offset, range.bytes.size()}.fits(vertexCapacity))
                throw std::length_error("Skin upload exceeds the vertex buffer");
    }
};

} // namespace engine::gpu::passes::stream
