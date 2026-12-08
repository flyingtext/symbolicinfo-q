#pragma once
#include "carrier/common/circuit/registry.hpp"
#include <algorithm>
#include "carrier/representation/deferred/front/boundary_phase.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"

namespace carrier::circuit {
inline std::optional<Candidate> recognize_diagonal_product_mixer(
    std::span<const QuantumOperation> ops,const Integer& qubits,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=0;
    if(!policy.enabled("0101") || qubits<1 || ops.empty())return {};
    const auto width=detail::index(qubits);std::size_t terms=0;bool mixing=false,phase=false,polynomial=false;
    std::vector<Integer> rows(width);for(std::size_t q=0;q<width;++q)rows[q]=Integer(1)<<q;
    auto closed=[&]{for(std::size_t q=0;q<width;++q)if(rows[q]!=(Integer(1)<<q))return false;return true;};
    std::vector<bool> mixed(width);std::size_t mixers=0;
    const auto cx=Gate::cx(0,1,policy).matrix();
    for(const auto& op:ops){
        if(scanned)++*scanned;
        if(const auto* p=std::get_if<PhasePolynomial>(&op)){
            polynomial=true;terms+=p->angles.size()+p->exact_angles.size();phase=true;mixers=0;std::fill(mixed.begin(),mixed.end(),false);
        }else if(const auto* g=std::get_if<Gate>(&op)){
            if(g->diagonal()){++terms;phase=true;}
            else if(g->targets().size()==2 && g->matrix()==cx){rows[detail::index(g->targets()[1])]^=rows[detail::index(g->targets()[0])];}
            else if(g->targets().size()==1){if(!closed())return {};if(phase){mixing=true;const auto q=detail::index(g->targets()[0]);if(q>=width)return {};if(!mixed[q]){mixed[q]=true;++mixers;}}}
            else return {};
        }else return {};
    }
    if(!closed() || !mixing || (terms<32 && !(polynomial && width<=10 && terms && mixers==width)))return {};
    // Exact Clifford blocks have a polynomial open quadratic representation;
    // keep them out of the exponential phase/mixer execution candidate.
    if(ops.size()>=8) {
        bool clifford=true,hadamard=false;
        for(const auto& op:ops) {
            const auto* gate=std::get_if<Gate>(&op);if(!gate){clifford=false;break;}
            const auto kind=structure::clifford(*gate);if(kind==structure::Clifford::none){clifford=false;break;}
            hadamard|=kind==structure::Clifford::h;
        }
        if(clifford && hadamard && policy.enabled("0076"))return {};
    }
    if(recognize_boundary_phase(ops,qubits,policy,nullptr))return {};
    std::vector<Integer> wires;for(std::size_t q=0;q<width;++q)wires.emplace_back(q);
    return Candidate{ops.size(),std::move(wires),{},"diagonal-product-mixer"};
}
inline bool registered_execution_region(const QuantumCircuit& c,optimization::Policy p){
    const auto candidate=Registry::recognize(c.operations(),c.qubits(),p,nullptr);
    return candidate && !candidate->family.empty() && candidate->consumed==c.operations().size();
}
}
