#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
namespace carrier::optimization {
struct MixedBasisRequest {const QuantumCircuit& source;std::size_t block_depth;Policy policy;};
using MixedBasisStrategy=Strategy<Semantic::deferred,Engine::representation,MixedBasisRequest,QuantumCircuit>;
class SelectWalshBasis final : public MixedBasisStrategy {
public: QuantumCircuit execute(MixedBasisRequest) const override;
};
class KeepLocalBasis final : public MixedBasisStrategy {
public: QuantumCircuit execute(MixedBasisRequest r) const override {return r.source.with_matrix_sharing(r.policy.enabled("0162",r.source.matrix_sharing()));}
};
inline const MixedBasisStrategy& mixed_basis(const Policy& policy) {
 static const SelectWalshBasis select;static const KeepLocalBasis keep;
 return policy.enabled("0014")?static_cast<const MixedBasisStrategy&>(select):keep;
}
}
