#include "carrier/representation/deferred/front/specialized_recognition.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include <set>
namespace carrier {
namespace {
using namespace structure;
std::optional<circuit::Candidate> candidate(std::span<const QuantumOperation> ops,std::size_t count) {
    if(count<2)return {};
    std::set<Integer> wires;
    for(std::size_t i=0;i<count;++i)for(const auto& q:std::get<Gate>(ops[i]).targets())wires.insert(q);
    return circuit::Candidate{count,{wires.begin(),wires.end()}};
}
std::span<const QuantumOperation> window(std::span<const QuantumOperation> ops,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=1;
    return policy.enabled("0076")?ops.first(std::min(ops.size(),std::size_t(128))):ops.first(0);
}
}
std::optional<circuit::Candidate> recognize_shared_control(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    ops=window(ops,p,scanned);auto run=structure::control_run(ops);return run?candidate(ops,run->count):std::nullopt;
}
std::optional<circuit::Candidate> recognize_affine_permutation(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    ops=window(ops,p,scanned);std::size_t n=0;std::set<Integer> connected;
    for(const auto& op:ops) {
        const auto* g=std::get_if<Gate>(&op);if(!g)break;const auto c=structure::clifford(*g);
        if(c!=Clifford::x && c!=Clifford::cx && c!=Clifford::swap)break;
        if(n && std::none_of(g->targets().begin(),g->targets().end(),[&](const auto& q){return connected.count(q);}))break;
        connected.insert(g->targets().begin(),g->targets().end());++n;
    }
    return candidate(ops,n);
}
std::optional<circuit::Candidate> recognize_clifford_frame(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    ops=window(ops,p,scanned);std::size_t n=0;bool reducible=false;const Gate* previous=nullptr;
    for(const auto& op:ops) {
        const auto* g=std::get_if<Gate>(&op);if(!g)break;auto c=structure::clifford(*g);if(c==Clifford::none)break;
        reducible|=c==Clifford::x || c==Clifford::y || c==Clifford::z || (previous && structure::inverse_pair(*previous,*g));
        previous=g;++n;
    }
    return reducible?candidate(ops,n):std::nullopt;
}
std::optional<circuit::Candidate> recognize_commuting_pauli(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    ops=window(ops,p,scanned);std::vector<structure::Pauli> terms;std::size_t n=0;bool duplicate=false;
    for(const auto& op:ops) {
        const auto* g=std::get_if<Gate>(&op);if(!g)break;auto term=structure::pauli(*g);if(!term)break;
        if(std::any_of(terms.begin(),terms.end(),[&](const auto& t){return !structure::commutes(t,*term);}))break;
        duplicate|=std::any_of(terms.begin(),terms.end(),[&](const auto& t){return t.x==term->x && t.z==term->z;});terms.push_back(*term);++n;
    }
    return duplicate?candidate(ops,n):std::nullopt;
}
std::optional<circuit::Candidate> recognize_conjugation_shell(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    ops=window(ops,p,scanned);
    if(ops.empty())return {};
    const auto* first=std::get_if<Gate>(&ops.front());if(!first || structure::clifford(*first)==Clifford::none)return {};
    // Prefer the complete shell, including a multi-operation center.
    for(std::size_t n=ops.size();n>=3;--n)
        if(structure::conjugation_depth(ops.first(n)))return candidate(ops,n);
    return {};
}
std::optional<circuit::Candidate> recognize_conserved_sector(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    ops=window(ops,p,scanned);std::set<Integer> wires;std::size_t n=0;
    for(const auto& op:ops) {
        const auto* g=std::get_if<Gate>(&op);if(!g || !structure::conserves(*g,false))break;
        auto next=wires;next.insert(g->targets().begin(),g->targets().end());if(next.size()>6)break;
        wires=std::move(next);++n;
    }
    return n>=3?candidate(ops,n):std::nullopt;
}
}
