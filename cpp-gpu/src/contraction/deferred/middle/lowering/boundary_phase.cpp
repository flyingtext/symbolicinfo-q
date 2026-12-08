#include "carrier/contraction/deferred/middle/lowering/boundary_phase.hpp"
#include "carrier/representation/deferred/front/boundary_phase.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier {
circuit::Rewrite lower_boundary_phase(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite result;if(!s.boundary().parameters.empty())return result;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    const auto n=s.boundary().inputs.size();
    auto candidate=recognize_boundary_phase(ops,Integer(n),s.context().policy,nullptr);
    if(!candidate || candidate->wires.size()!=n)return result;
    if(n>cells/2 || ops.size()>cells){result.outcome=circuit::Outcome::cell_budget;return result;}
    std::vector<std::size_t> current(n);for(std::size_t q=0;q<n;++q)current[q]=q;
    std::map<std::size_t,Number> unary;
    std::map<std::pair<std::size_t,std::size_t>,Number> binary;
    Number scale=s.scale();
    auto merge=[](auto& map,const auto& key,const Number& v){auto [it,added]=map.try_emplace(key,v);if(!added)it->second=it->second*v;if(it->second==Number(1))map.erase(it);};
    auto edge=[&](std::size_t a,std::size_t b,const Number& v){if(a>b)std::swap(a,b);merge(binary,std::make_pair(a,b),v);};
    for(const auto& op:ops) {
        if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
            if(p->angles.size()>cells || p->exact_angles.size()>cells-p->angles.size()){result.outcome=circuit::Outcome::cell_budget;return result;}
            for(const auto& [mask,z]:p->trigonometric_terms(s.context().policy)) {
                const Number even(z);if(even==Number(0))return result;
                scale=scale*even;
                if(mask==0)continue;
                const Number ratio=conjugate(even)/even;
                const auto a=current[boost::multiprecision::lsb(mask)];merge(unary,a,ratio);
                const Integer rest=mask&(mask-1);
                if(rest!=0){const auto b=current[boost::multiprecision::lsb(rest)];merge(unary,b,ratio);edge(a,b,Number(1)/(ratio*ratio));}
                if(unary.size()+binary.size()>cells){result.outcome=circuit::Outcome::cell_budget;return result;}
            }
            continue;
        }
        const auto& g=std::get<Gate>(op);const auto kind=structure::clifford(g);
        const auto a=detail::index(g.targets()[0]);
        if(kind==structure::Clifford::swap)std::swap(current[a],current[detail::index(g.targets()[1])]);
        else if(kind==structure::Clifford::h){edge(current[a],current[a]+n,-1);current[a]+=n;scale=scale*g.matrix()[0];}
        else {
            const auto& m=g.matrix();const auto d=g.targets().size()==1?2u:4u;
            if(m[0]==Number(0))return result;
            scale=scale*m[0];
            merge(unary,current[a],m[d+1]/m[0]);
            if(d==4) {
                const auto b=detail::index(g.targets()[1]);
                if(m[5]==Number(0) || m[10]==Number(0))return result;
                merge(unary,current[b],m[10]/m[0]);edge(current[a],current[b],m[15]*m[0]/(m[5]*m[10]));
            }
        }
        if(unary.size()+binary.size()>cells){result.outcome=circuit::Outcome::cell_budget;return result;}
    }
    std::vector<Integer> variables(2*n);
    for(std::size_t q=0;q<n;++q){variables[q]=s.boundary().inputs[q].variable;variables[current[q]]=s.boundary().outputs[q].variable;}
    BoundaryPhaseSlicePayload payload;
    for(const auto& [q,v]:unary)payload.unary.emplace(variables[q],v);
    for(const auto& [p,v]:binary){auto a=variables[p.first],b=variables[p.second];if(a>b)std::swap(a,b);payload.binary.emplace(std::make_pair(a,b),v);}
    auto next=CarrierSlice::boundary_phase(s.boundary(),std::move(payload),s.context(),scale,s.residual(),s.origin());
    result.before=local_slice_cost(s);result.after=local_slice_cost(next);
    if(result.after>=result.before){result.outcome=circuit::Outcome::non_improving;return result;}
    result.replacement=std::move(next);result.outcome=circuit::Outcome::applied;return result;
}
}
