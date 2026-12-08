#pragma once
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
namespace carrier::structure {
// Exact reversible update target ^= truth(controls), not a named gate match.
struct BooleanXor { Integer target; std::vector<Integer> controls; std::vector<bool> truth; };
std::optional<BooleanXor> boolean_xor(const Gate&);
bool boolean_phase_operation(const QuantumOperation&);
}
