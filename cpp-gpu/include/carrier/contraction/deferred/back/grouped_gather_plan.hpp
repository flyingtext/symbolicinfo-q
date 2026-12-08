#pragma once
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <set>
#include "carrier/common/optimization/policy.hpp"
namespace carrier {
// Plan whole-bond eliminations before Boolean rewrites erase TT structure.
class GroupedGatherPlan final {
public:
    struct Stats {Integer steps=0, cells=0, declined=0, csr_steps=0;};
    static std::vector<Factor> execute(const FactorGraph&,const std::set<Integer>& retained={},
        std::size_t max_axes=16,Stats* stats=nullptr,optimization::Policy policy={});
};
}
