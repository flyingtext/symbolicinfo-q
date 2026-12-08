#pragma once
#include "carrier/common/numeric/number.hpp"
#include <cstddef>
namespace carrier {
enum class FactorNetworkMode { automatic, disabled, enabled };
struct FactorNetworkOptions {
    FactorNetworkMode mode = FactorNetworkMode::automatic;
    // Explicit diagnostic override; ordinary execution only conditions over-budget leaves.
    bool force_conditioning = false;
    std::size_t max_depth = 6, target_factors = 64, max_boundary = 16, min_work = 65536, max_scope = 22,
                memo_units = 262144;
    // Structural/numeric workspace allowance; not a process RSS limit.
    std::size_t workspace_bytes = 64 * 1024 * 1024;
    static FactorNetworkMode configured_mode();
};
struct LayerReport {
    bool parent_uses_layers = false;
    std::size_t compiled_carriers = 0;
    std::size_t layers = 0, carriers = 0, regions = 0, merges = 0, eliminated = 0, message_units = 0;
};
struct FactorNetworkReport {
    Integer leaf_work = 0, assignments = 0, evaluated_nodes = 0;
    std::size_t width = 0, cuts = 0;
    std::size_t regions = 0, max_boundary = 0, message_units = 0;
    std::size_t carriers = 1, splits = 0, shared_children = 0, zero_children = 0, leaves = 0;
    std::size_t walsh_factors = 0, dd_factors = 0, depth = 0, cache_hits = 0;
    std::size_t workspace_budget = 0;
};
} // namespace carrier
