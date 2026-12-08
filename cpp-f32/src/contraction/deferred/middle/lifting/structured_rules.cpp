#include "carrier/contraction/deferred/middle/lifting/structured_rules.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/contraction/deferred/back/sector_operator.hpp"
#include <set>
namespace carrier {
namespace {
using namespace structure;
bool enabled(const CarrierSlice& s){return s.context().policy.enabled("0076") && s.boundary().parameters.empty();}
circuit::Rewrite accept(const CarrierSlice& s,CarrierSlice next) {
    circuit::Rewrite r;r.before=local_slice_cost(s);r.after=local_slice_cost(next);
    if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(next);r.outcome=circuit::Outcome::applied;return r;
}
std::vector<Integer> support(const Pauli& p) {
    Integer mask=p.x|p.z;std::vector<Integer> q;while(mask!=0){q.emplace_back(boost::multiprecision::lsb(mask));mask&=mask-1;}return q;
}
// All terms, including identity, are retained. This is an open operator network.
CarrierSlice pauli_network(const CarrierSlice& s,const std::vector<Pauli>& terms,std::size_t cells) {
    Integer fresh=0;for(const auto& p:s.boundary().ports())if(p.variable>=fresh)fresh=p.variable+1;
    std::vector<Integer> current;for(const auto& p:s.boundary().inputs)current.push_back(p.variable);
    std::vector<Factor> factors;std::size_t used=0;
    auto append=[&](Factor f){if(f.entries.size()>cells-used)throw std::length_error("Pauli cell budget");used+=f.entries.size();factors.push_back(std::move(f));};
    for(const auto& term:terms) {
        const auto active=support(term);const Integer bond=fresh++;
        append({{bond},{{0,term.a},{1,term.b*imaginary_power(weight_mod4(term.x&term.z))}}});
        for(const auto& q:active) {
            const auto i=detail::index(q);const Integer out=fresh++;Factor f{{current.at(i),out,bond},{}};
            for(unsigned x=0;x<2;++x) {
                f.entries.emplace(Integer(x+2*x),1);
                const unsigned y=x^(((term.x>>i)&1)!=0?1u:0u);
                f.entries.emplace(Integer(x+2*y+4),Number(x && ((term.z>>i)&1)!=0?-1:1));
            }
            append(std::move(f));current[i]=out;
        }
    }
    for(std::size_t q=0;q<current.size();++q)append({{current[q],s.boundary().outputs[q].variable},{{0,1},{3,1}}});
    return CarrierSlice::factorized(s.boundary(),std::move(factors),s.context(),s.scale(),s.residual(),s.origin());
}
CarrierSlice pauli_operations(const CarrierSlice& s,const std::vector<Pauli>& terms,std::size_t cells) {
    std::vector<QuantumOperation> ops;std::size_t used=0;
    for(const auto& p:terms) {
        const auto wires=support(p);if(wires.size()>3)throw std::length_error("Pauli gate boundary");
        const auto n=std::size_t(1)<<wires.size();if(n*n>cells-used)throw std::length_error("Pauli cell budget");used+=n*n;
        Integer xmask=0,zmask=0;for(std::size_t q=0;q<wires.size();++q){if(((p.x>>detail::index(wires[q]))&1)!=0)xmask|=Integer(1)<<q;if(((p.z>>detail::index(wires[q]))&1)!=0)zmask|=Integer(1)<<q;}
        std::vector<Number> matrix(n*n);const auto flip=detail::index(xmask);const auto phase=imaginary_power(weight_mod4(xmask&zmask));
        for(std::size_t x=0;x<n;++x){matrix[x*n+x]=p.a;matrix[(x^flip)*n+x]=matrix[(x^flip)*n+x]+p.b*phase*Number(parity(Integer(x)&zmask)?-1:1);}
        ops.emplace_back(Gate(wires,std::move(matrix),s.context().policy));
    }
    return CarrierSlice::operations(s.boundary(),std::move(ops),s.context(),s.scale(),s.residual(),s.origin());
}
circuit::Rewrite choose_pauli(const CarrierSlice& s,const std::vector<Pauli>& terms,std::size_t cells) {
    std::optional<CarrierSlice> best;
    try{best=pauli_network(s,terms,cells);}catch(const std::length_error&){}
    try{auto compact=pauli_operations(s,terms,cells);if(!best || local_slice_cost(compact)<local_slice_cost(*best))best=std::move(compact);}catch(const std::length_error&){}
    if(!best){circuit::Rewrite r;r.outcome=circuit::Outcome::cell_budget;return r;}
    return accept(s,std::move(*best));
}
}
circuit::Rewrite lift_clifford_frame(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!enabled(s))return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;if(ops.size()<2)return r;
    for(const auto& op:ops){const auto* g=std::get_if<Gate>(&op);if(!g || clifford(*g)==Clifford::none)return r;}
    if(ops.size()>cells){r.outcome=circuit::Outcome::cell_budget;return r;}
    Integer x=0,z=0;unsigned phase=0;std::vector<Gate> body;
    for(const auto& op:ops) {
        const auto& g=std::get<Gate>(op);const auto c=clifford(g);
        if(c==Clifford::x || c==Clifford::y || c==Clifford::z) {
            Integer px=0,pz=0;const Integer mask=Integer(1)<<detail::index(g.targets()[0]);
            if(c!=Clifford::z)px=mask;
            if(c!=Clifford::x)pz=mask;
            const Integer nx=x^px,nz=z^pz;
            const int exponent=int(weight_mod4(px&pz))+int(weight_mod4(x&z))-int(weight_mod4(nx&nz))+2*int(parity(pz&x));
            phase=(phase+unsigned((exponent+8)%4))%4;x=nx;z=nz;
        } else {
            conjugate_pauli(c,g.targets(),x,z,phase);
            if(!body.empty() && inverse_pair(body.back(),g))body.pop_back();else body.push_back(g);
        }
    }
    std::vector<QuantumOperation> reduced;for(auto& g:body)reduced.emplace_back(std::move(g));
    for(std::size_t q=0;q<s.boundary().inputs.size();++q) {
        const bool a=((x>>q)&1)!=0,b=((z>>q)&1)!=0;
        if(a&&b)reduced.emplace_back(Gate::y(Integer(q),s.context().policy));
        else if(a)reduced.emplace_back(Gate::x(Integer(q),s.context().policy));
        else if(b)reduced.emplace_back(Gate::z(Integer(q),s.context().policy));
    }
    return accept(s,CarrierSlice::operations(s.boundary(),std::move(reduced),s.context(),s.scale()*imaginary_power(phase),s.residual(),s.origin()));
}
circuit::Rewrite lift_commuting_pauli(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!enabled(s))return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;if(ops.size()<2)return r;
    std::vector<Pauli> terms;bool changed=false;
    for(const auto& op:ops) {
        const auto* g=std::get_if<Gate>(&op);if(!g)return r;auto term=pauli(*g);if(!term)return r;
        if(std::any_of(terms.begin(),terms.end(),[&](const auto& t){return !commutes(t,*term);}))return r;
        auto existing=std::find_if(terms.begin(),terms.end(),[&](const auto& t){return t.x==term->x && t.z==term->z;});
        if(existing==terms.end())terms.push_back(*term);
        else {const Number a=existing->a*term->a+existing->b*term->b,b=existing->a*term->b+existing->b*term->a;existing->a=a;existing->b=b;changed=true;}
    }
    return changed?choose_pauli(s,terms,cells):r;
}
circuit::Rewrite lift_conjugation_shell(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!enabled(s))return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    const auto depth=conjugation_depth(ops);if(!depth)return r;
    if(ops.size()>cells){r.outcome=circuit::Outcome::cell_budget;return r;}
    std::vector<Pauli> terms;
    for(std::size_t j=depth;j<ops.size()-depth;++j) {
        auto term=*pauli(std::get<Gate>(ops[j]));unsigned phase=0;
        for(std::size_t i=depth;i-->0;) {
            const auto& g=std::get<Gate>(ops[i]);
            conjugate_pauli(clifford(g),g.targets(),term.x,term.z,phase,true);
        }
        term.b=term.b*imaginary_power(phase);
        // Move only through proven commuting terms. Noncommuting centers keep order.
        bool merged=false;
        for(auto it=terms.rbegin();it!=terms.rend();++it) {
            if(!commutes(*it,term))break;
            if(it->x==term.x && it->z==term.z) {
                const Number a=it->a*term.a+it->b*term.b;
                it->b=it->a*term.b+it->b*term.a;it->a=a;merged=true;break;
            }
        }
        if(!merged)terms.push_back(std::move(term));
    }
    return choose_pauli(s,terms,cells);
}
circuit::Rewrite lift_conserved_sector(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!enabled(s) || s.boundary().inputs.size()>6)return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;if(ops.size()<3)return r;
    bool number=true;
    for(const auto& op:ops){const auto* g=std::get_if<Gate>(&op);if(!g || !conserves(*g,false))return r;number&=conserves(*g,true);}
    try {
        auto f=sector_operator(s,number,cells);
        return accept(s,CarrierSlice::tensor(s.boundary(),std::move(f),s.context(),s.scale(),s.residual(),s.origin()));
    }catch(const std::length_error&){r.outcome=circuit::Outcome::cell_budget;return r;}
}
}
