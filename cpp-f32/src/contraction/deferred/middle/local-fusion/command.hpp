#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {
struct LocalFusionRequest {std::vector<QuantumOperation>& operations;const Gate& gate;Policy policy;};
class LocalFusionCommand : public StageAction<Semantic::deferred,Engine::contraction> {
public: virtual void execute(LocalFusionRequest) const=0;
};
class FuseLocalGates final : public LocalFusionCommand {
public: void execute(LocalFusionRequest) const override;
};
class AppendLocalGate final : public LocalFusionCommand {
public: void execute(LocalFusionRequest r) const override {r.operations.emplace_back(r.gate.with_matrix_sharing(r.policy.enabled("0162",r.gate.matrix_sharing())));}
};
inline const LocalFusionCommand& local_fusion(const Policy& policy) {
 static const FuseLocalGates fused;static const AppendLocalGate append;
 return policy.enabled("0076")?static_cast<const LocalFusionCommand&>(fused):append;
}
}
