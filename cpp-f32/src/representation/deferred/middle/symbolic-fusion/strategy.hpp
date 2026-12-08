#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
namespace carrier::optimization {
struct SymbolicFusionRequest {const SymbolicGateMatrix& after;const SymbolicGateMatrix& before;Policy policy={};};
using SymbolicFusionStrategy=Strategy<Semantic::deferred,Engine::representation,SymbolicFusionRequest,std::shared_ptr<const SymbolicGateMatrix>>;
class ExactSymbolicProduct final : public SymbolicFusionStrategy {
public: std::shared_ptr<const SymbolicGateMatrix> execute(SymbolicFusionRequest) const override;
};
class NumericProductFallback final : public SymbolicFusionStrategy {
public: std::shared_ptr<const SymbolicGateMatrix> execute(SymbolicFusionRequest) const override {return {};}
};
inline const SymbolicFusionStrategy& symbolic_fusion(const Policy& policy) {
 static const ExactSymbolicProduct exact;static const NumericProductFallback numeric;
 return policy.enabled("0075")?static_cast<const SymbolicFusionStrategy&>(exact):numeric;
}
}
