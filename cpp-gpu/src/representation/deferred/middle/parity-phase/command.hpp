#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {
struct ParityPhaseRequest {const QuantumCircuit& source;Policy policy={};};
using ParityPhaseCommand=Strategy<Semantic::deferred,Engine::representation,ParityPhaseRequest,QuantumCircuit>;
class CompactParityFrame final : public ParityPhaseCommand {
public: QuantumCircuit execute(ParityPhaseRequest) const override;
};
class OriginalParityFrame final : public ParityPhaseCommand {
public: QuantumCircuit execute(ParityPhaseRequest r) const override {return r.source;}
};
inline auto parity_phase(const Policy& policy) {
 static const CompactParityFrame compact;static const OriginalParityFrame original;
 const auto& selected=policy.enabled("0100")?static_cast<const ParityPhaseCommand&>(compact):original;
 return PolicyBoundStrategy<ParityPhaseCommand,ParityPhaseRequest,QuantumCircuit>(selected,policy);
}
}
