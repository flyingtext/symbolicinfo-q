#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
namespace carrier::optimization {
using SamplingComponents=std::vector<std::pair<Factor,std::vector<std::size_t>>>;
struct ComponentTableRequest {const SamplingComponents* components;const TensorTrain* train;std::size_t qubits;const Policy& policy;};
using ComponentTableStrategy=Strategy<Semantic::distribution,Engine::representation,ComponentTableRequest,std::shared_ptr<const DecisionSamplingTable>>;
class PreparedComponents final : public ComponentTableStrategy {
public: std::shared_ptr<const DecisionSamplingTable> execute(ComponentTableRequest) const override;
};
class GeneralComponentMass final : public ComponentTableStrategy {
public: std::shared_ptr<const DecisionSamplingTable> execute(ComponentTableRequest) const override {return {};}
};
inline const ComponentTableStrategy& component_table(const Policy& policy) {
    static const PreparedComponents prepared;static const GeneralComponentMass general;
    return policy.enabled("0165")?static_cast<const ComponentTableStrategy&>(prepared):general;
}
}
