// SPDX-License-Identifier: MIT
#include "transport.hpp"
#include "passes/temporal.hpp"

namespace engine::gpu::passes::temporal {

std::vector<std::uint64_t> shareTargets(std::span<const RenderTarget> views, std::uint64_t& available,
                                        TemporalHistory tier, std::uint64_t limit, std::uint64_t unit) {
    std::vector<std::uint64_t> shares(views.size());
    for (const auto wanted : {TemporalHistory::output, tier})
        for (std::size_t i = 0; i < views.size(); ++i) {
            available += pairBytes(shares[i], unit);
            shares[i] = detail::temporalBytes(wanted, views[i].width, views[i].height, limit,
                                              available - available % (2 * unit));
            available -= pairBytes(shares[i], unit);
        }
    return shares;
}

} // namespace engine::gpu::passes::temporal
