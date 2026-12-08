#include "carrier/representation/deferred/front/boolean_phase.hpp"
#include "carrier/representation/deferred/middle/boolean_phase.hpp"
#include <set>
namespace carrier {
std::optional<circuit::Candidate> recognize_boolean_phase(std::span<const QuantumOperation> ops,const Integer& qubits,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=1;
    if(!policy.enabled("0076"))return {};
    std::set<Integer> wires;std::size_t count=0;bool special=false;
    for(const auto& op:ops.first(std::min(ops.size(),std::size_t(128)))) {
        if(!structure::boolean_phase_operation(op))break;
        if(const auto* g=std::get_if<Gate>(&op)) {
            for(const auto& q:g->targets())if(q<0 || q>=qubits)throw std::out_of_range("Boolean phase wire outside register");
            wires.insert(g->targets().begin(),g->targets().end());
            const auto c=structure::clifford(*g);
            special|=c!=structure::Clifford::x && c!=structure::Clifford::cx && c!=structure::Clifford::swap;
        } else {
            special=true;const auto& p=std::get<PhasePolynomial>(op);
            auto collect=[&](const auto& terms){for(const auto& [m,a]:terms){(void)a;if(m<0 || (m>>detail::index(qubits))!=0)throw std::out_of_range("Boolean phase mask outside register");Integer mask=m;while(mask!=0){wires.insert(Integer(boost::multiprecision::lsb(mask)));mask&=mask-1;}}};
            collect(p.angles);collect(p.exact_angles);
        }
        ++count;
    }
    if(count<2 || !special)return {};
    return circuit::Candidate{count,{wires.begin(),wires.end()}};
}
}
