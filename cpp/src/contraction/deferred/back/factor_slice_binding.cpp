#include <set>
#include "carrier/contraction/deferred/back/boundary_phase.hpp"
#include "carrier/contraction/deferred/back/factor_slice_binding.hpp"
namespace carrier {
FactorSliceBinding bind_factor_slice(const CarrierSlice& s,const std::vector<Integer>& wires,bool bra,const std::function<Integer()>& fresh) {
    if(!s.boundary().parameters.empty())throw std::invalid_argument("unbound factor slice parameters");
    FactorSliceBinding result;
    if(const auto* f=std::get_if<Factor>(&s.payload()))result.factors.push_back(*f);
    else if(std::holds_alternative<BoundaryPhaseSlicePayload>(s.payload()))result.factors=boundary_phase_factors(s);
    else result.factors=std::get<FactorizedSlicePayload>(s.payload()).factors;
    std::map<Integer,Integer> mapping;std::set<Integer> physical,assigned;
    for(const auto& port:s.boundary().inputs) {
        if(!port.wire || !physical.insert(*port.wire).second)throw std::invalid_argument("invalid factor slice input binding");
        const auto v=wires.at(detail::index(*port.wire));
        if(v<0 || !assigned.insert(v).second)throw std::invalid_argument("aliased factor slice inputs");
        mapping.emplace(port.variable,v);
    }
    std::set<Integer> output_wires;
    for(const auto& port:s.boundary().outputs) {
        if(!port.wire || !physical.count(*port.wire) || !output_wires.insert(*port.wire).second)throw std::invalid_argument("invalid factor slice output binding");
        const auto v=fresh();if(v<0 || !assigned.insert(v).second)throw std::invalid_argument("invalid fresh variable");
        mapping.emplace(port.variable,v);result.outputs.push_back(v);
    }
    for(auto& f:result.factors) {
        for(auto& v:f.variables) {
            if(!mapping.count(v)) {
                const auto next=fresh();if(next<0 || !assigned.insert(next).second)throw std::invalid_argument("invalid fresh bond");
                mapping.emplace(v,next);
            }
            v=mapping.at(v);
        }
        for(auto& [k,v]:f.entries){(void)k;if(bra)v=conjugate(v);}
    }
    if(!(s.scale()==Number(1)))result.factors.push_back({{},{{0,bra?conjugate(s.scale()):s.scale()}}});
    return result;
}
}
