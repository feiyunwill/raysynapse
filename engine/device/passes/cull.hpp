// SPDX-License-Identifier: MIT
#pragma once

#include "../cull.hpp"
#include "../rhi/types.hpp"

namespace engine::gpu::passes {

// Bounds follow animation, while index ranges stay tied to uploaded geometry.
// The CPU route uses the very same table as the indirect command generator.
class Cull {
  public:
    struct Buffers {
        std::uint64_t params, bounds, commands, arguments;

        // A per-flight upload can hold all three inputs. Keep each write
        // inside its own slice even when the whole allocation would fit.
        static Buffers packed(std::uint64_t bytes, std::uint64_t list, std::uint64_t args) {
            if (list < sizeof(cull::Params) || list > bytes || list % 4)
                throw std::invalid_argument("Invalid culling upload layout");
            return {sizeof(cull::Params), list - sizeof(cull::Params), bytes - list, args};
        }
    };
    struct Dispatch {
        cull::Params params;
        std::uint32_t groups;
        std::size_t boundsBytes, commandBytes, argumentBytes;
    };

    template<class Warn>
    bool prepare(std::span<const render::Draw> source, std::span<const render::Draw> uploaded,
                 std::span<const unsigned> ids, std::uint32_t firstSkinned, std::size_t capacity,
                 bool instanceRuns, bool available, Warn warn) {
        if (source.size() != capacity || uploaded.size() != capacity)
            throw std::invalid_argument("Rebuild the device after scene topology changes");
        if (cull::refresh(source, firstSkinned, table))
            ++revision;
        if (!available) {
            plan.commands.clear();
            plan.runs.clear();
            return false;
        }
        if (plan.build(uploaded, ids, instanceRuns, capacity))
            return true;
        if (!warned) {
            warn();
            warned = true;
        }
        return false;
    }

    std::span<const unsigned> survivors(const glm::mat4& vp, std::span<const render::Instance> instances,
                                        std::span<const unsigned> ids) {
        cull::filter(vp, instances, table, ids, kept);
        return kept;
    }

    // Validate all input slices and the exact generated prefix before the
    // first host write. The forward batch checks the shared instance binding.
    [[nodiscard]] Dispatch dispatch(const glm::mat4& vp, std::uint32_t layout, std::size_t instances,
                                    Buffers room) const {
        const auto count = plan.commands.size();
        const auto params = cull::params(vp, count, layout, instances);
        const auto bounds = table.size() * sizeof(cull::Bounds);
        const auto commands = count * sizeof(cull::Command);
        const auto args = count * params.info.y * sizeof(std::uint32_t);
        if (instances != table.size() || !rhi::ByteRange{0, sizeof(params)}.fits(room.params) ||
            !rhi::ByteRange{0, bounds}.fits(room.bounds) ||
            (count && (!rhi::ByteRange{0, commands}.fits(room.commands) || !rhi::ByteRange{0, args}.fits(room.arguments))))
            throw std::invalid_argument("Culling buffers too small");
        return {params, cull::groups(count), bounds, commands, args};
    }

    cull::Plan plan;
    std::vector<cull::Bounds> table;
    std::uint64_t revision = 0;

  private:
    std::vector<unsigned> kept;
    bool warned = false;
};

} // namespace engine::gpu::passes
