#include "carrier/representation/deferred/front/boundary_phase.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include <set>
namespace carrier {
std::optional<circuit::Candidate> recognize_boundary_phase(std::span<const QuantumOperation> ops,const Integer& width,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=1;
    if(!policy.enabled("0076") || ops.size()<3 || ops.size()>4096)return {};
    std::map<Integer,bool> crossed;bool phase=false,all_clifford=true;
    for(const auto& op:ops) {
        if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
            auto collect=[&](const auto& terms){for(const auto& [mask,v]:terms) {
                if(mask<0 || (mask!=0 && Integer(boost::multiprecision::msb(mask))>=width))throw std::out_of_range("boundary phase mask");
                Integer bits=mask;unsigned count=0;
                while(bits!=0){if(++count>2)return false;crossed.try_emplace(Integer(boost::multiprecision::lsb(bits)),false);bits&=bits-1;}
            }return true;};
            if(!collect(p->angles) || !collect(p->exact_angles))return {};
            phase=true;all_clifford=false;continue;
        }
        const auto* g=std::get_if<Gate>(&op);if(!g)return {};
        all_clifford &= structure::clifford(*g)!=structure::Clifford::none;
        for(const auto& q:g->targets()){if(q<0 || q>=width)throw std::out_of_range("boundary phase wire");crossed.try_emplace(q,false);}
        if(structure::clifford(*g)==structure::Clifford::swap)std::swap(crossed.at(g->targets()[0]),crossed.at(g->targets()[1]));
        else if(structure::clifford(*g)==structure::Clifford::h){auto& done=crossed.at(g->targets()[0]);if(done)return {};done=true;}
        else if(g->diagonal() && !g->targets().empty() && g->targets().size()<=2)phase=true;
        else return {};
    }
    std::vector<Integer> wires;for(const auto& [q,done]:crossed){if(!done)return {};wires.push_back(q);}
    if(!phase || (all_clifford && ops.size()>=8))return {};
    if(scanned)*scanned=ops.size();
    return circuit::Candidate{ops.size(),std::move(wires),{},"boundary-phase"};
}
}
