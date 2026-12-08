#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier::optimization {
struct DiagonalAccumulationRequest {
    std::span<const QuantumOperation> operations;
    Policy policy;
    std::size_t work=65536;
};
class AccumulateDiagonalOperations final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    std::vector<QuantumOperation> execute(DiagonalAccumulationRequest) const;
};
// Preserves explicit layer boundaries and the initial state.
QuantumCircuit accumulate_diagonals(const QuantumCircuit&,Policy,std::size_t work=65536);
}
namespace carrier {
circuit::Rewrite lift_diagonal_accumulation(const CarrierSlice&,std::size_t work);
}
