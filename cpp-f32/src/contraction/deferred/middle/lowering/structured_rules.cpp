#include "carrier/contraction/deferred/middle/lowering/structured_rules.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier {
namespace {
Integer next_id(const CarrierSlice& s){Integer id=0;for(const auto& p:s.boundary().ports())if(p.variable>=id)id=p.variable+1;return id;}
circuit::Rewrite accept(const CarrierSlice& s,CarrierSlice next) {
    circuit::Rewrite r;r.before=local_slice_cost(s);r.after=local_slice_cost(next);
    if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(next);r.outcome=circuit::Outcome::applied;return r;
}
}
circuit::Rewrite lower_shared_control(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!s.context().policy.enabled("0076") || !s.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    const auto run=structure::control_run(ops);if(!run || run->count!=ops.size())return r;
    const auto n=s.boundary().inputs.size(),control=detail::index(run->control);
    if(n>cells/8){r.outcome=circuit::Outcome::cell_budget;return r;}
    using M=structure::Matrix2;const M identity{1,0,0,1};
    std::vector<std::array<M,2>> matrices(n,{identity,identity});std::array<Number,2> weights{1,1};
    for(const auto& op:ops) {
        const auto& g=std::get<Gate>(op);
        if(g.targets().size()==1) {
            const auto q=detail::index(g.targets()[0]);
            if(q==control){weights[0]=g.matrix()[0]*weights[0];weights[1]=g.matrix()[3]*weights[1];}
            else {M m;std::copy(g.matrix().begin(),g.matrix().end(),m.begin());for(auto& branch:matrices[q])branch=structure::multiply(m,branch);}
        } else {
            const auto c=g.targets()[0]==run->control?0u:1u;const auto t=1-c;const auto q=detail::index(g.targets()[t]);
            for(std::size_t term=0;term<2;++term) {
                M m;for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x)m[y*2+x]=g.matrix()[((term<<c)|(y<<t))*4+((term<<c)|(x<<t))];
                matrices[q][term]=structure::multiply(m,matrices[q][term]);
            }
        }
    }
    const Integer bond=next_id(s);std::vector<Factor> factors;
    for(std::size_t q=0;q<n;++q) {
        Factor f{{s.boundary().inputs[q].variable,s.boundary().outputs[q].variable,bond},{}};
        for(std::size_t term=0;term<2;++term)for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x) {
            const Number value=q==control?(x==term && y==term?weights[term]:Number(0)):matrices[q][term][2*y+x];
            if(!(value==Number(0)))f.entries.emplace(Integer(x+2*y+4*term),value);
        }
        factors.push_back(std::move(f));
    }
    return accept(s,CarrierSlice::factorized(s.boundary(),std::move(factors),s.context(),s.scale(),s.residual(),s.origin()));
}
circuit::Rewrite lower_affine_permutation(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!s.context().policy.enabled("0076") || !s.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;if(ops.size()<2)return r;
    const auto n=s.boundary().inputs.size();if(n>cells/2){r.outcome=circuit::Outcome::cell_budget;return r;}
    std::vector<Integer> rows(n);std::vector<bool> offsets(n,false);
    for(std::size_t q=0;q<n;++q)rows[q]=Integer(1)<<q;
    for(const auto& op:ops) {
        const auto* g=std::get_if<Gate>(&op);if(!g)return r;const auto c=structure::clifford(*g);
        if(c!=structure::Clifford::x && c!=structure::Clifford::cx && c!=structure::Clifford::swap)return r;
        const auto a=detail::index(g->targets()[0]);
        if(c==structure::Clifford::x)offsets[a]=!offsets[a];
        else {const auto b=detail::index(g->targets()[1]);if(c==structure::Clifford::cx){rows[b]^=rows[a];offsets[b]=offsets[b]!=offsets[a];}
            else {std::swap(rows[a],rows[b]);const bool old=offsets[a];offsets[a]=offsets[b];offsets[b]=old;}}
    }
    Integer fresh=next_id(s);std::map<Integer,Integer> shared;
    for(std::size_t q=0;q<n;++q)shared.emplace(Integer(1)<<q,s.boundary().inputs[q].variable);
    std::vector<Factor> factors;std::size_t used=0;
    std::function<Integer(const Integer&)> expression=[&](const Integer& mask)->Integer {
        if(auto it=shared.find(mask);it!=shared.end())return it->second;
        if(used>cells || cells-used<4)throw std::length_error("affine cell budget");
        const Integer bit=Integer(1)<<boost::multiprecision::lsb(mask);
        const Integer left=expression(Integer(mask^bit)),right=shared.at(bit),out=fresh++;
        if(used>cells || cells-used<4)throw std::length_error("affine cell budget");
        factors.push_back({{left,right,out},{{0,1},{3,1},{5,1},{6,1}}});used+=4;shared.emplace(mask,out);return out;
    };
    try {
        for(std::size_t q=0;q<n;++q) {
            const auto input=expression(rows[q]);if(used>cells || cells-used<2)throw std::length_error("affine cell budget");
            Factor f{{input,s.boundary().outputs[q].variable},{}};
            f.entries.emplace(offsets[q]?Integer(1):Integer(0),1);f.entries.emplace(offsets[q]?Integer(2):Integer(3),1);factors.push_back(std::move(f));used+=2;
        }
    } catch(const std::length_error&){r.outcome=circuit::Outcome::cell_budget;return r;}
    return accept(s,CarrierSlice::factorized(s.boundary(),std::move(factors),s.context(),s.scale(),s.residual(),s.origin()));
}
}
