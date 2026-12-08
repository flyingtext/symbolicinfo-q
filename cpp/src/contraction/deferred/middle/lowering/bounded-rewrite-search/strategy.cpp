#include "carrier/contraction/deferred/middle/survey_optimization.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
namespace carrier::optimization {
std::vector<QuantumOperation> BoundedRewriteSearch::execute(const std::vector<QuantumOperation>& ops,SurveyWork& work,Policy policy) {
    if(ops.size()>32)return ops;
    // Certified identities expose cancellations; transient growth is private.
    // CX = H(target) CZ H(target), CZ = H(target) CX H(target), SWAP = CX CX(reverse) CX.
    auto best=ops;
    std::vector<std::vector<QuantumOperation>> frontier{ops},seen{ops};
    for(unsigned depth=0;depth<2 && !frontier.empty();++depth) {
        std::vector<std::vector<QuantumOperation>> next;
        for(const auto& state:frontier)for(std::size_t i=0;i<state.size();++i) {
            if(!work.spend())return best;
            const auto* g=std::get_if<Gate>(&state[i]);if(!g)continue;
            const auto kind=structure::clifford(*g);
            if(kind!=structure::Clifford::cx && kind!=structure::Clifford::cz && kind!=structure::Clifford::swap)continue;
            const auto a=g->targets()[0],b=g->targets()[1];
            std::vector<QuantumOperation> candidate(state.begin(),state.begin()+i);
            if(kind==structure::Clifford::swap) {
                candidate.emplace_back(Gate::cx(a,b,policy));candidate.emplace_back(Gate::cx(b,a,policy));candidate.emplace_back(Gate::cx(a,b,policy));
            } else {
                candidate.emplace_back(Gate::h(b,policy));
                if(kind==structure::Clifford::cz)candidate.emplace_back(Gate::cx(a,b,policy));
                else candidate.emplace_back(Gate({a,b},{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,-1},policy));
                candidate.emplace_back(Gate::h(b,policy));
            }
            candidate.insert(candidate.end(),state.begin()+i+1,state.end());
            candidate=DependencyRegions::execute(candidate,work);
            if(work.exhausted)return best;
            if(candidate.size()<best.size())best=candidate;
            if(std::find(seen.begin(),seen.end(),candidate)!=seen.end())continue;
            if(next.size()<12){seen.push_back(candidate);next.push_back(std::move(candidate));}
        }
        frontier=std::move(next);
    }
    return best;
}
}
