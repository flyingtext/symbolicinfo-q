#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
namespace carrier::optimization {
struct CompressedEvolutionRequest {const QuantumCircuit& source;std::size_t max_operations,max_nodes,budget;PrefixAbsorber::Report* report;Policy policy{};};
using CompressedEvolutionStrategy=Strategy<Semantic::deferred,Engine::representation,CompressedEvolutionRequest,QuantumCircuit>;
class AbsorbCompressedPrefix final : public CompressedEvolutionStrategy {
public: QuantumCircuit execute(CompressedEvolutionRequest) const override;
};
class KeepCircuitPrefix final : public CompressedEvolutionStrategy {
public: QuantumCircuit execute(CompressedEvolutionRequest r) const override {if(r.report)*r.report={};return r.source.with_matrix_sharing(r.policy.enabled("0162",r.source.matrix_sharing()));}
};
inline auto compressed_evolution(const Policy& policy) {
 static const AbsorbCompressedPrefix absorb;static const KeepCircuitPrefix keep;
 const auto& selected=policy.enabled("0033")?static_cast<const CompressedEvolutionStrategy&>(absorb):keep;
 return PolicyBoundStrategy<CompressedEvolutionStrategy,CompressedEvolutionRequest,QuantumCircuit>(selected,policy);
}
}
