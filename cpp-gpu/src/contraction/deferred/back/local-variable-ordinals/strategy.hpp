#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
namespace carrier::optimization {
struct LabelPlanningRequest {
    const ContractionPlan::Scopes& source;
    const std::set<Integer>& retained;
    unsigned order;
    std::size_t limit;
    bool* remapped=nullptr;
    Policy policy={};
};
using LabelPlanningStrategy=Strategy<Semantic::deferred,Engine::contraction,LabelPlanningRequest,ContractionPlan>;
class OrdinalLabels final : public LabelPlanningStrategy {public: ContractionPlan execute(LabelPlanningRequest) const override;};
class OriginalLabels final : public LabelPlanningStrategy {public: ContractionPlan execute(LabelPlanningRequest) const override;};
inline const LabelPlanningStrategy& label_planner(const Policy& policy) {
    static const OrdinalLabels ordinal;static const OriginalLabels original;
    return policy.enabled("0046")?static_cast<const LabelPlanningStrategy&>(ordinal):original;
}
}
