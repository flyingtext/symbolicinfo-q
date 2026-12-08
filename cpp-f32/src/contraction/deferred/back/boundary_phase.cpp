#include "carrier/contraction/deferred/back/boundary_phase.hpp"
#include <set>
namespace carrier {
std::vector<Factor> boundary_phase_factors(const CarrierSlice& s) {
    const auto& p=std::get<BoundaryPhaseSlicePayload>(s.payload());std::vector<Factor> result;std::set<Integer> present;
    for(const auto& [q,v]:p.unary){result.push_back({{q},{{0,1},{1,v}}});present.insert(q);}
    for(const auto& [pair,v]:p.binary){result.push_back({{pair.first,pair.second},{{0,1},{1,1},{2,1},{3,v}}});present.insert(pair.first);present.insert(pair.second);}
    for(const auto& port:s.boundary().ports())if(!present.count(port.variable))result.push_back({{port.variable},{{0,1},{1,1}}});
    return result;
}
}
