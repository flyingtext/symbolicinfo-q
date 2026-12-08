#include "carrier/representation/deferred/front/local_region_recognition.hpp"
#include <set>
namespace carrier {
std::optional<std::vector<Integer>> operation_support(const QuantumOperation& op) {
    if(const auto* c=std::get_if<ControlledGate>(&op))return c->support();
    if(const auto* g=std::get_if<Gate>(&op))return g->targets();
    Integer mask=0;
    auto collect=[&](const auto& terms){for(const auto& [m,v]:terms){(void)v;mask|=m;}};
    if(const auto* p=std::get_if<PhasePolynomial>(&op)){collect(p->angles);collect(p->exact_angles);}
    else if(const auto* w=std::get_if<WalshDiagonal>(&op))collect(w->coefficients);
    else return {}; // Filters are ordering barriers even when their support is small.
    if(mask<0)return {};
    std::vector<Integer> out;while(mask!=0){out.emplace_back(boost::multiprecision::lsb(mask));mask&=mask-1;}
    return out;
}
namespace {
bool diagonal(const QuantumOperation& op) {
    const auto* g=std::get_if<Gate>(&op);return g?g->diagonal():!std::holds_alternative<QuantumFilter>(op);
}
bool intersects(const std::vector<Integer>& a,const std::set<Integer>& b) {
    return std::any_of(a.begin(),a.end(),[&](const auto& q){return b.count(q);});
}
std::optional<circuit::Candidate> gather(std::span<const QuantumOperation> ops,const std::set<Integer>& allowed,bool only_diagonal,bool one_pair) {
    std::set<Integer> blocked,touched;std::vector<std::size_t> selected;std::size_t pairs=0,singles=0;
    // Bounded lookahead limits compiler work, not register size or execution support.
    for(std::size_t i=0;i<std::min(ops.size(),std::size_t(128));++i) {
        const auto support=operation_support(ops[i]);if(!support)break;
        const bool eligible=std::all_of(support->begin(),support->end(),[&](const auto& q){return allowed.count(q);}) &&
            (!only_diagonal || diagonal(ops[i])) && (!one_pair || support->size()<2 || pairs==0);
        if(eligible && !intersects(*support,blocked)) {
            selected.push_back(i);touched.insert(support->begin(),support->end());
            if(support->size()==2)++pairs;else if(support->size()==1)++singles;
        } else blocked.insert(support->begin(),support->end());
    }
    if(selected.empty() || selected.front()!=0 || selected.size()<2 || (one_pair && (pairs!=1 || singles<2)))return {};
    return circuit::Candidate{selected.size(),{touched.begin(),touched.end()},std::move(selected)};
}
}
std::optional<circuit::Candidate> recognize_low_rank_pair(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    if(scanned)*scanned=1;if(!p.enabled("0076") || ops.empty())return {};
    auto first=operation_support(ops[0]);if(!first || first->empty() || first->size()>2)return {};
    std::set<Integer> pair(first->begin(),first->end());
    if(pair.size()==1) {
        for(std::size_t i=1;i<std::min(ops.size(),std::size_t(128));++i) {
            auto s=operation_support(ops[i]);if(!s)return {};
            if(!intersects(*s,pair))continue;
            if(s->size()>2)return {};
            if(s->size()==2){pair.insert(s->begin(),s->end());break;}
        }
    }
    if(pair.size()!=2)return {};
    return gather(ops,pair,false,true);
}
std::optional<circuit::Candidate> recognize_diagonal_region(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    if(scanned)*scanned=1;if(!p.enabled("0176") || ops.empty() || !diagonal(ops[0]))return {};
    auto first=operation_support(ops[0]);if(!first || first->size()>3)return {};
    std::set<Integer> allowed(first->begin(),first->end()),blocked;
    for(std::size_t i=0;i<std::min(ops.size(),std::size_t(128));++i) {
        auto s=operation_support(ops[i]);if(!s)break;
        auto next=allowed;next.insert(s->begin(),s->end());
        if(diagonal(ops[i]) && !intersects(*s,blocked) && next.size()<=3)allowed=std::move(next);
        else blocked.insert(s->begin(),s->end());
    }
    return gather(ops,allowed,true,false);
}
std::optional<circuit::Candidate> recognize_bounded_region(std::span<const QuantumOperation> ops,const Integer&,optimization::Policy p,std::size_t* scanned) {
    if(scanned)*scanned=1;if(!p.enabled("0076") || ops.empty())return {};
    auto first=operation_support(ops[0]);if(!first || first->empty() || first->size()>3)return {};
    std::set<Integer> allowed(first->begin(),first->end());
    // Do not group disconnected single-wire runs; grow only a connected region.
    for(std::size_t i=1;i<std::min(ops.size(),std::size_t(32));++i) {
        auto s=operation_support(ops[i]);if(!s)break;
        if(!intersects(*s,allowed))continue;
        auto next=allowed;next.insert(s->begin(),s->end());
        if(next.size()>3)break;
        allowed=std::move(next);
    }
    return gather(ops,allowed,false,false);
}
}
