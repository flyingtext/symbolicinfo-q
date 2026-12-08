#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
namespace carrier {
// Query-local Fourier rewrite. Nonunitary H_raw factors stay inside the tensor
// representation; the public Gate invariant remains unitary.
class KetLowering final {
public:
    static FactorGraph open(const QuantumCircuit&,std::size_t* rewritten=nullptr,optimization::Policy policy = {});
    static FactorGraph diagonalized(const QuantumCircuit&,const Integer& key,std::size_t* rewritten=nullptr,optimization::Policy policy = {});
};
}
