#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <span>
namespace carrier {
// Recognize only unitary local gates and commuting Pauli-Z phase slices.
// Rejected operations remain in the caller's original circuit.
class ObservableFront final {
public:
    static bool eligible(std::span<const QuantumOperation> ops) {
        if(ops.size()>4096)return false;
        for(const auto& op:ops){
            if(std::holds_alternative<PhasePolynomial>(op))continue;
            const auto* gate=std::get_if<Gate>(&op);
            if(!gate || gate->targets().empty() || gate->targets().size()>2)return false;
            // Gate construction already validates unitarity in this precision.
        }
        return true;
    }
};
}
