#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"

namespace carrier {
// Query-specific U† O U simplification. Never used for ket amplitudes.
class BornCompiler final {
public:
    static QuantumCircuit compile(const QuantumCircuit& source,const std::vector<Predicate>& conditions);
};
} // namespace carrier
