#include "carrier/representation/deferred/middle/component_algebra.hpp"
#include <set>
namespace carrier {
std::optional<std::vector<Integer>> algebra_support(const QuantumOperation& op) {
    if(const auto* g=std::get_if<Gate>(&op))return g->targets();
    Integer mask=0;
    if(const auto* p=std::get_if<PhasePolynomial>(&op)){for(const auto& [m,v]:p->angles)mask|=m;for(const auto& [m,v]:p->exact_angles)mask|=m;}
    else if(const auto* p=std::get_if<WalshDiagonal>(&op)){for(const auto& [m,v]:p->coefficients)mask|=m;}
    else return {};
    if(mask<0)throw std::out_of_range("negative algebra mask");
    std::vector<Integer> out;while(mask!=0){out.emplace_back(boost::multiprecision::lsb(mask));mask&=mask-1;}return out;
}
bool algebra_clifford(std::span<const QuantumOperation> ops) {
    for(const auto& op:ops){const auto* g=std::get_if<Gate>(&op);if(!g || structure::clifford(*g)==structure::Clifford::none)return false;}return true;
}
std::optional<std::vector<OperatorComponent>> operator_components(std::span<const QuantumOperation> ops) {
    if(ops.empty() || ops.size()>4096)return {};
    std::map<Integer,Integer> parent;std::map<Integer,std::size_t> sizes;
    auto root=[&](Integer q){while(parent.at(q)!=q)q=parent.at(q);return q;};
    std::vector<std::vector<Integer>> supports;
    for(const auto& op:ops) {
        auto support=algebra_support(op);if(!support || support->size()>3)return {};
        for(const auto& q:*support){parent.try_emplace(q,q);sizes.try_emplace(q,1);}
        if(!support->empty())for(const auto& q:*support) {
            auto a=root(support->front()),b=root(q);if(a==b)continue;
            if(sizes.at(a)+sizes.at(b)>3)return {};
            parent[b]=a;sizes[a]+=sizes.at(b);
        }
        supports.push_back(std::move(*support));
    }
    std::map<Integer,OperatorComponent> groups;
    for(const auto& [q,p]:parent)groups[root(q)].wires.push_back(q);
    for(std::size_t i=0;i<ops.size();++i)groups[supports[i].empty()?Integer(-1):root(supports[i][0])].operations.push_back(i);
    std::vector<OperatorComponent> result;for(auto& [q,c]:groups)result.push_back(std::move(c));return result;
}
namespace {
bool inverse(const QuantumOperation& a,const QuantumOperation& b) {
    if(const auto* x=std::get_if<Gate>(&a)){const auto* y=std::get_if<Gate>(&b);return y && structure::inverse_pair(*x,*y);}
    const auto* x=std::get_if<PhasePolynomial>(&a);const auto* y=std::get_if<PhasePolynomial>(&b);if(!x || !y)return false;
    auto opposite=[](const auto& left,const auto& right){if(left.size()!=right.size())return false;for(const auto& [m,v]:left){auto it=right.find(m);if(it==right.end() || !(v==-it->second))return false;}return true;};
    return opposite(x->angles,y->angles) && opposite(x->exact_angles,y->exact_angles);
}
bool diagonal(const QuantumOperation& op){if(const auto* g=std::get_if<Gate>(&op))return g->diagonal();return std::holds_alternative<PhasePolynomial>(op) || std::holds_alternative<WalshDiagonal>(op);}
}
std::vector<QuantumOperation> cancel_operator_inverses(std::span<const QuantumOperation> ops) {
    std::vector<QuantumOperation> result;
    std::vector<std::optional<std::vector<Integer>>> supports;
    for(const auto& op:ops) {
        const auto support=algebra_support(op);bool removed=false;
        for(std::size_t scan=0;scan<64 && scan<result.size();++scan) {
            const auto j=result.size()-1-scan;
            if(!support || !supports[j])break;
            if(inverse(result[j],op)){result.erase(result.begin()+j);supports.erase(supports.begin()+j);removed=true;break;}
            if(diagonal(op) && diagonal(result[j]))continue;
            bool shared=false;for(const auto& a:*support)for(const auto& b:*supports[j])shared|=a==b;
            if(shared)break;
        }
        if(!removed){result.push_back(op);supports.push_back(support);}
    }
    return result;
}
std::size_t operator_period(std::span<const QuantumOperation> ops,const std::vector<std::size_t>& ids) {
    for(std::size_t p=1;p<=16 && p<=ids.size()/2;++p) {
        if(ids.size()%p)continue;
        bool match=true;
        for(std::size_t i=p;i<ids.size();++i)if(!(ops[ids[i]]==ops[ids[i%p]])){match=false;break;}
        if(match)return p;
    }
    return ids.size();
}
}
