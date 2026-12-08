#include "carrier/contraction/deferred/back/ket_lowering.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
namespace carrier {
FactorGraph KetLowering::diagonalized(const QuantumCircuit& source,const Integer& key,std::size_t* rewritten,optimization::Policy policy) {
    if(key<0 || (key>>detail::index(source.qubits()))!=0) throw std::out_of_range("amplitude key outside quantum register");
    auto graph=open(source,rewritten,policy);graph.predicate(Predicate::subcube((Integer(1)<<graph.outputs_.size())-1,key),graph.outputs_);return graph;
}
}
