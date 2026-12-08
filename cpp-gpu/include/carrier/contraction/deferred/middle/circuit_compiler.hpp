#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {class SelectWalshBasis;class SearchCompiledCandidates;class LocalCompilationOnly;}
namespace carrier {
class CircuitCompiler final {
public:
    struct SearchReport {Integer rounds=0,candidates=0,absorbed=0;};
    static QuantumCircuit compile(const QuantumCircuit& source,optimization::Policy policy = {});
    static QuantumCircuit search(const QuantumCircuit&,std::size_t rounds=4,
        std::size_t max_operations=32,std::size_t max_wires=10,std::size_t max_nodes=2048,
        SearchReport* report=nullptr,optimization::Policy policy = {});
private:
    friend class optimization::SelectWalshBasis;
    static QuantumCircuit mixed_basis_impl(const QuantumCircuit&,std::size_t,optimization::Policy);
    friend class optimization::SearchCompiledCandidates;
    friend class optimization::LocalCompilationOnly;
    static QuantumCircuit search_impl(const QuantumCircuit&,std::size_t,std::size_t,std::size_t,std::size_t,SearchReport*,optimization::Policy);
    static QuantumCircuit local_only(const QuantumCircuit&,SearchReport*,optimization::Policy);
    static QuantumCircuit local(const QuantumCircuit&,bool frames=true,std::size_t block_depth=0,optimization::Policy policy = {});
};
} // namespace carrier
