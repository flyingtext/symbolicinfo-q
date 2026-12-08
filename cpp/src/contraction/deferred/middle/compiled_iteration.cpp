#include "contraction/deferred/middle/iteration-depth-compilation/strategy.hpp"
namespace carrier {
std::optional<CompiledIteration> CompiledIteration::compile(const std::vector<Gate>& gates,std::size_t wires,optimization::Policy policy) {
 return optimization::iteration(policy).compile(gates,wires,policy);
}
CompiledIteration CompiledIteration::power(Integer repetitions) const {
 return optimization::iteration(optimizations_).power(*this,std::move(repetitions));
}
QuantumCircuit CompiledIteration::append_to(const QuantumCircuit& circuit) const {
    std::vector<QuantumOperation> operations;for(const auto& gate:gates_) operations.emplace_back(gate);
    return circuit.appended_many(std::move(operations));
}
}
