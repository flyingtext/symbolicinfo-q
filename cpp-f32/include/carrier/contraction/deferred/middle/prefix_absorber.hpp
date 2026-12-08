#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {class AbsorbCompressedPrefix;}
namespace carrier {
class PrefixAbsorber final {
public:
    struct Report {Integer absorbed=0, candidates=0, state_entries=0;};
    static QuantumCircuit absorb_compressed(const QuantumCircuit&,std::size_t max_operations=32,
        std::size_t max_nodes=2048,std::size_t work_budget=262144,Report* report=nullptr,optimization::Policy policy = {});
    static QuantumCircuit absorb(const QuantumCircuit&,std::size_t max_wires=10,
        std::size_t max_operations=32,std::size_t max_nodes=2048,Report* report=nullptr,optimization::Policy policy={});
private:
    friend class optimization::AbsorbCompressedPrefix;
    static QuantumCircuit absorb_compressed_impl(const QuantumCircuit&,std::size_t,std::size_t,std::size_t,Report*,optimization::Policy);
};
}
