#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
namespace carrier::optimization {
struct DirectDecisionRequest {
 const DecisionMassPlan* plan;const Integer& mask;const Integer& pattern;
 std::size_t bit;Policy policy;
};
class DirectDecisionBranch final : public Strategy<Semantic::distribution,Engine::sampling,DirectDecisionRequest,std::optional<std::array<Number,2>>> {
public:
 std::optional<std::array<Number,2>> execute(DirectDecisionRequest request) const override {
  if(!request.plan || !request.policy.enabled("0020"))return {};
  return request.plan->conditional_split(request.mask,request.pattern,request.bit);
 }
};
}
