#pragma once
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
namespace carrier {
struct OperatorComponent { std::vector<Integer> wires;std::vector<std::size_t> operations; };
std::optional<std::vector<Integer>> algebra_support(const QuantumOperation&);
bool algebra_clifford(std::span<const QuantumOperation>);
std::optional<std::vector<OperatorComponent>> operator_components(std::span<const QuantumOperation>);
std::vector<QuantumOperation> cancel_operator_inverses(std::span<const QuantumOperation>);
std::size_t operator_period(std::span<const QuantumOperation>,const std::vector<std::size_t>&);
}
