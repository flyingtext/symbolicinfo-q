#pragma once
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <array>
namespace carrier {
// Snapshot-owned DAG. Cache keys contain only the output bits a node depends on.
// Interned boundaries also share reverse elimination suffixes across query plans.
class ConditionalPlanCache final {
public:
    struct Stats { Integer plans, hits, misses, shared_boundaries; };
    ConditionalPlanCache(std::vector<AdaptiveFactor> factors,std::vector<Integer> outputs,bool projective=false,optimization::Policy optimizations = {});
    Number mass(Integer mask,Integer pattern) const;
    std::array<Number,2> split(Integer mask,Integer pattern,std::size_t bit) const;
    // Shared-scale weights, not absolute masses. Requires projective mode.
    std::array<Number,2> conditional_split(Integer mask,Integer pattern,std::size_t bit) const;
    Stats stats() const;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};
}
