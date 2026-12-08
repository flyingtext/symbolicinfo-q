#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {class PrepareOutputFrontier;}
namespace carrier {
// Per-wire causal output frontier: mixing blocks only its dependent wires.
class QueryPeeler final {
public:
    struct Result {Integer key;Number factor=1;};
    explicit QueryPeeler(const QuantumCircuit&,optimization::Policy policy = {});
    const QuantumCircuit& prefix() const {return prefix_;}
    Result resolve(Integer key) const;
    Integer removed() const {return Integer(reverse_.size());}
private:
    friend class optimization::PrepareOutputFrontier;
    void prepare(const QuantumCircuit&);
    optimization::Policy optimizations_;
    QuantumCircuit prefix_;
    std::vector<QuantumOperation> reverse_;
};
}
