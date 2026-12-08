#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
namespace carrier::optimization {
struct RefinementRequest {
    std::vector<AdaptiveFactor> factors;
    const std::set<Integer>& retained;
    const RepresentationPolicy& policy;
    std::size_t max_scope;
};
class RefinementCommand : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    virtual std::vector<AdaptiveFactor> execute(RefinementRequest) const=0;
};
class FixedPointRefinement final : public RefinementCommand {
public:
    std::vector<AdaptiveFactor> execute(RefinementRequest) const override;
};
class UnrefinedFactors final : public RefinementCommand {
public:
    std::vector<AdaptiveFactor> execute(RefinementRequest request) const override {return std::move(request.factors);}
};
}
