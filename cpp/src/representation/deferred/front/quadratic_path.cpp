#include "carrier/representation/deferred/front/quadratic_path.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include <set>
namespace carrier {
std::optional<circuit::Candidate> recognize_quadratic_path(std::span<const QuantumOperation> ops,const Integer& qubits,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=1;
    if(!policy.enabled("0076"))return {};
    std::size_t count=0;bool hadamard=false;std::set<Integer> wires;
    for(const auto& op:ops.first(std::min(ops.size(),std::size_t(4096)))) {
        const auto* gate=std::get_if<Gate>(&op);if(!gate)break;
        const auto c=structure::clifford(*gate);if(c==structure::Clifford::none)break;
        for(const auto& q:gate->targets()){if(q<0 || q>=qubits)throw std::out_of_range("quadratic candidate wire outside register");wires.insert(q);}
        hadamard|=c==structure::Clifford::h;++count;
    }
    // Leave tiny local identities and purely affine/diagonal regions to cheaper rules.
    if(count<8 || !hadamard)return {};
    if(scanned)*scanned=count;
    return circuit::Candidate{count,{wires.begin(),wires.end()},{},"quadratic-path"};
}
}
