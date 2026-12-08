#include "carrier/contraction/deferred/middle/survey_optimization.hpp"
#include "carrier/representation/deferred/middle/component_algebra.hpp"
namespace carrier::optimization {
namespace {
std::optional<std::vector<Integer>> support(const QuantumOperation& op) {
    if(const auto* c=std::get_if<ControlledGate>(&op))return c->support();
    return algebra_support(op);
}
bool inverse(const QuantumOperation& a,const QuantumOperation& b) {
    if(const auto* x=std::get_if<ControlledGate>(&a)) {
        const auto* y=std::get_if<ControlledGate>(&b);
        return y && x->controls()==y->controls() && x->pattern()==y->pattern() && structure::inverse_pair(x->kernel(),y->kernel());
    }
    if(const auto* x=std::get_if<Gate>(&a)) {
        const auto* y=std::get_if<Gate>(&b);return y && structure::inverse_pair(*x,*y);
    }
    const auto* x=std::get_if<PhasePolynomial>(&a);const auto* y=std::get_if<PhasePolynomial>(&b);
    if(!x || !y)return false;
    auto opposite=[](const auto& l,const auto& r){if(l.size()!=r.size())return false;for(const auto& [m,v]:l){auto it=r.find(m);if(it==r.end() || !(v==-it->second))return false;}return true;};
    return opposite(x->angles,y->angles) && opposite(x->exact_angles,y->exact_angles);
}
bool diagonal(const QuantumOperation& op) {
    if(const auto* g=std::get_if<Gate>(&op))return g->diagonal();
    if(const auto* c=std::get_if<ControlledGate>(&op))return c->kernel().diagonal();
    return std::holds_alternative<PhasePolynomial>(op) || std::holds_alternative<WalshDiagonal>(op);
}
bool commute(const QuantumOperation& a,const QuantumOperation& b) {
    const auto sa=support(a),sb=support(b);if(!sa || !sb)return false;
    bool overlap=false;for(const auto& x:*sa)for(const auto& y:*sb)overlap|=x==y;
    if(!overlap || (diagonal(a) && diagonal(b)))return true;
    const auto* ga=std::get_if<Gate>(&a);const auto* gb=std::get_if<Gate>(&b);
    if(!ga || !gb)return false;
    const auto pa=structure::pauli(*ga),pb=structure::pauli(*gb);
    return pa && pb && structure::commutes(*pa,*pb);
}
}
std::vector<QuantumOperation> DependencyRegions::execute(const std::vector<QuantumOperation>& ops,SurveyWork& work) {
    std::vector<QuantumOperation> result;
    for(const auto& op:ops) {
        bool removed=false;
        for(std::size_t j=result.size();j>0;--j) {
            if(!work.spend())return ops; // No partially traversed sequence is published.
            if(inverse(result[j-1],op)){result.erase(result.begin()+j-1);removed=true;break;}
            if(!commute(result[j-1],op))break;
        }
        if(!removed)result.push_back(op);
    }
    return result;
}
}
