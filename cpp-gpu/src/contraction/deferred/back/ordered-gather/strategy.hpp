#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/grouped_gather_plan.hpp"
namespace carrier::optimization {
struct OrderedGatherRequest {
    const FactorGraph& graph;
    const std::set<Integer>& retained;
    std::size_t max_axes;
    GroupedGatherPlan::Stats* stats;
    const Policy& policy;
};
using OrderedGatherStrategy=Strategy<Semantic::deferred,Engine::contraction,OrderedGatherRequest,std::vector<Factor>>;
class WholeBondGather final : public OrderedGatherStrategy {public: std::vector<Factor> execute(OrderedGatherRequest) const override;};
class PreserveBondFactors final : public OrderedGatherStrategy {public: std::vector<Factor> execute(OrderedGatherRequest) const override;};
inline const OrderedGatherStrategy& ordered_gather(const Policy& policy) {
    static const WholeBondGather grouped;static const PreserveBondFactors reference;
    return policy.enabled("0077")?static_cast<const OrderedGatherStrategy&>(grouped):reference;
}
}
