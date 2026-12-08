#pragma once
#include "carrier/representation/deferred/middle/carrier_map.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier {
// Owns exactly one representation backend. Carrier exposes it as a const engine;
// a session compiler edits its private snapshot before publication.
class RepresentationEngine final {
public:
    explicit RepresentationEngine(CarrierMap map) : backend_(std::move(map)) {}
    explicit RepresentationEngine(QuantumCircuit circuit) : backend_(std::move(circuit)) {}
    bool is_quantum() const { return std::holds_alternative<QuantumCircuit>(backend_); }
    const CarrierMap& map() const { return std::get<CarrierMap>(backend_); }
    CarrierMap& map() { return std::get<CarrierMap>(backend_); }
    const QuantumCircuit& circuit() const { return std::get<QuantumCircuit>(backend_); }
    QuantumCircuit& circuit() { return std::get<QuantumCircuit>(backend_); }
    void compile(optimization::Policy policy = {}) {
        if(is_quantum()) circuit()=circuit().compile(policy);
        else map()=map().with_optimizations(policy).compile();
    }
private:
    std::variant<CarrierMap,QuantumCircuit> backend_;
};
} // namespace carrier
