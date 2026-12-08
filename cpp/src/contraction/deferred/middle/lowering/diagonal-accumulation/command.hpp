#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <span>
namespace carrier::optimization {
// Borrowed ranges of existing operations, not another persistent IR.
struct DiagonalRun { std::size_t begin, end; bool diagonal; };
class PrepareDiagonalRuns final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    std::optional<std::vector<DiagonalRun>> execute(std::span<const QuantumOperation>,std::size_t& work) const;
    std::vector<QuantumOperation> lower(std::span<const QuantumOperation>,std::size_t& work,Policy) const;
};
}
