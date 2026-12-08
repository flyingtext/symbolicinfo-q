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

#include "carrier/representation/distribution/middle/decision_sampling_dag.hpp"
namespace carrier::optimization {
struct OrderedBornRequest { DecisionSamplingDag& dag; std::size_t budget; };
using OrderedBornStrategy=Strategy<Semantic::distribution,Engine::representation,OrderedBornRequest,void>;
class OrderedBornDag final : public OrderedBornStrategy {
public: void execute(OrderedBornRequest r) const override {r.dag.prepare_ordered(r.budget);}
};
class ConditionalBornDag final : public OrderedBornStrategy {
public: void execute(OrderedBornRequest) const override {}
};
inline const OrderedBornStrategy& ordered_born_dag(const Policy& policy) {
 static const OrderedBornDag ordered;static const ConditionalBornDag conditional;
 return policy.enabled("0087")?static_cast<const OrderedBornStrategy&>(ordered):conditional;
}
}
