#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <set>
namespace carrier {
// Exact, non-growing substitution of sparse Boolean functional constraints.
class FunctionalReducer final {
public:
    static std::vector<Factor> reduce(std::vector<Factor>,const std::set<Integer>& retained = {}, optimization::Policy = {});
};
}
