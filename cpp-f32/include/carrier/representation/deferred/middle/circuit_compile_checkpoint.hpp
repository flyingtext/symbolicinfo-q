#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier {
class CircuitCompileCheckpoint final {
public:
    explicit CircuitCompileCheckpoint(QuantumCircuit source,optimization::Policy policy = {});
    CircuitCompileCheckpoint advance(Integer budget) const;
    QuantumCircuit snapshot() const;
    bool complete() const { return complete_; }
    Integer passes() const { return passes_; }
    Integer work() const { return work_; }
private:
    optimization::Policy optimizations_;
    QuantumCircuit current_;
    std::vector<QuantumOperation> next_;
    std::size_t cursor_ = 0;
    Integer passes_ = 0, work_ = 0;
    bool complete_ = false;
    void step();
    friend class CircuitCompiler;
};
} // namespace carrier
