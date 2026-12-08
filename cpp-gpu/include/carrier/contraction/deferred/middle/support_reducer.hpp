#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"

namespace carrier {
// Exact support propagation. Fixed coordinates retain one indicator so that
// output queries and subsequent sums preserve their original domains.
class SupportReducer final {
public:
    static std::vector<Factor> reduce(const std::vector<Factor>& source, optimization::Policy = {});
};
}
