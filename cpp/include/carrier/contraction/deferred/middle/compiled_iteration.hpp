#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {class CompiledBlockPower;class OriginalBlockRepeat;}
namespace carrier {
// State-independent bounded local kernel; wide diagonal blocks remain factored.
class CompiledIteration final {
public:
    static std::optional<CompiledIteration> compile(const std::vector<Gate>&,std::size_t max_wires=4,optimization::Policy policy = {});
    CompiledIteration power(Integer repetitions) const;
    const std::vector<Gate>& gates() const {return gates_;}
    QuantumCircuit append_to(const QuantumCircuit&) const;
private:
    friend class optimization::CompiledBlockPower;
    friend class optimization::OriginalBlockRepeat;
    static std::optional<CompiledIteration> compile_kernel(const std::vector<Gate>&,std::size_t,optimization::Policy);
    CompiledIteration power_kernel(Integer) const;
    std::vector<Gate> gates_;
    optimization::Policy optimizations_;
    static Gate compose(const Gate& after,const Gate& before,optimization::Policy policy);
};
}
