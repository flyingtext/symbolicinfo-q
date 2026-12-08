#pragma once
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
namespace carrier::optimization {
struct GatherRequest {
    const GatherSite& site;
    const std::vector<Integer>& scope;
    const std::vector<Integer>& output;
    const std::vector<AdaptiveFactor>& factors;
    bool* used_csr=nullptr;
    Policy policy{};
};
using GatherStrategy=Strategy<Semantic::deferred,Engine::contraction,GatherRequest,Factor>;
class CsrGather final : public GatherStrategy {public: Factor execute(GatherRequest) const override;};
class ScatterGather final : public GatherStrategy {public: Factor execute(GatherRequest) const override;};
inline PolicyBoundStrategy<GatherStrategy,GatherRequest,Factor> gather_strategy(const Policy& policy) {
    static const CsrGather csr;static const ScatterGather scatter;
    return {policy.enabled("0160")?static_cast<const GatherStrategy&>(csr):scatter,policy};
}
}
