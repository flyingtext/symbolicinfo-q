#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
namespace carrier::optimization {
struct BornDagRequest {const std::vector<AdaptiveFactor>& factors;const std::vector<Integer>& outputs;std::size_t budget;Policy policy;};
using BornDagStrategy=Strategy<Semantic::distribution,Engine::representation,BornDagRequest,std::optional<DecisionMassPlan>>;
class PreparedBornDag final : public BornDagStrategy {
public: std::optional<DecisionMassPlan> execute(BornDagRequest) const override;
};
class GeneralBornContraction final : public BornDagStrategy {
public: std::optional<DecisionMassPlan> execute(BornDagRequest) const override {return {};}
};
inline const BornDagStrategy& born_dag(const Policy& policy) {
    static const PreparedBornDag prepared;static const GeneralBornContraction general;
    return policy.enabled("0087")?static_cast<const BornDagStrategy&>(prepared):general;
}
}
