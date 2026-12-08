#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
#define CARRIER_DECLARE_RECOGNIZER(name) std::optional<circuit::Candidate> recognize_##name(std::span<const QuantumOperation>,const Integer&,optimization::Policy,std::size_t*);
CARRIER_DECLARE_RECOGNIZER(shared_control)
CARRIER_DECLARE_RECOGNIZER(affine_permutation)
CARRIER_DECLARE_RECOGNIZER(clifford_frame)
CARRIER_DECLARE_RECOGNIZER(commuting_pauli)
CARRIER_DECLARE_RECOGNIZER(conjugation_shell)
CARRIER_DECLARE_RECOGNIZER(conserved_sector)
#undef CARRIER_DECLARE_RECOGNIZER
}
