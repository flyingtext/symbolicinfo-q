#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
std::optional<std::vector<Integer>> operation_support(const QuantumOperation&);
std::optional<circuit::Candidate> recognize_low_rank_pair(std::span<const QuantumOperation>,const Integer&,optimization::Policy,std::size_t*);
std::optional<circuit::Candidate> recognize_diagonal_region(std::span<const QuantumOperation>,const Integer&,optimization::Policy,std::size_t*);
std::optional<circuit::Candidate> recognize_bounded_region(std::span<const QuantumOperation>,const Integer&,optimization::Policy,std::size_t*);
}
