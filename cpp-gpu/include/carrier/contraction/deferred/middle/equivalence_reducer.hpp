#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <set>
namespace carrier {
class EquivalenceReducer final {
public:
    static std::vector<Factor> reduce(const std::vector<Factor>&,const std::set<Integer>& retained, optimization::Policy = {});
};
}
