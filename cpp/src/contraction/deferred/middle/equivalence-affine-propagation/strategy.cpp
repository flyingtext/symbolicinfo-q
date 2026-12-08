#include "contraction/deferred/middle/equivalence-affine-propagation/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier::optimization {
std::vector<Factor> EquivalencePropagation::execute(EquivalenceRequest request) const {
    const auto& source=request.factors;
    const NumericBitOperations bits(request.policy);
    const auto& retained=request.retained;

    using namespace tensor_detail;
    struct Node { Integer parent; bool flip=false,protected_output=false; std::size_t size=1; };
    std::map<Integer,Node> nodes;
    for(const auto& f:source) for(const auto& v:f.variables) nodes.try_emplace(v,Node{v,false,retained.contains(v),1});
    std::function<std::pair<Integer,bool>(const Integer&)> root=[&](const Integer& v)->std::pair<Integer,bool> {
        auto& node=nodes.at(v);
        if(node.parent==v) return {v,false};
        auto [parent,flip]=root(node.parent); node.flip=node.flip!=flip; node.parent=parent;
        return {node.parent,node.flip};
    };
    std::vector<bool> consumed(source.size(),false);
    for(std::size_t i=0;i<source.size();++i) {
        const auto& f=source[i];
        if(f.spectrum || f.variables.size()!=2 || f.entries.size()!=2) continue;
        const bool equal=f.entries.contains(0)&&f.entries.contains(3);
        const bool opposite=f.entries.contains(1)&&f.entries.contains(2);
        if((!equal&&!opposite) || !f.entries.begin()->second.is_one() || !f.entries.rbegin()->second.is_one()) continue;
        auto [a,af]=root(f.variables[0]); auto [b,bf]=root(f.variables[1]);
        const bool flip=(af!=bf)!=opposite;
        if(a==b) { if(flip) return {Factor{{},{}}}; consumed[i]=true; continue; }
        if(nodes[a].protected_output && nodes[b].protected_output) continue;
        if(nodes[b].protected_output || (!nodes[a].protected_output && nodes[b].size>nodes[a].size)) std::swap(a,b);
        nodes[b].parent=a; nodes[b].flip=flip; nodes[a].size+=nodes[b].size;
        consumed[i]=true;
    }
    std::vector<Factor> result;
    std::set<Integer> live;
    for(std::size_t i=0;i<source.size();++i) if(!consumed[i]) {
        const auto& f=source[i]; Factor out;
        std::vector<std::pair<Integer,bool>> mapping;
        for(const auto& v:f.variables) {mapping.push_back(root(v));out.variables.push_back(mapping.back().first);}
        std::sort(out.variables.begin(),out.variables.end()); out.variables.erase(std::unique(out.variables.begin(),out.variables.end()),out.variables.end());
        live.insert(out.variables.begin(),out.variables.end());
        if(f.spectrum) out.spectrum.emplace();
        for(const auto& [key,value]:(f.spectrum?*f.spectrum:f.entries)) {
            Integer projected=0,assigned=0; bool sign=false,valid=true;
            for(std::size_t p=0;p<mapping.size();++p) {
                const auto position=std::lower_bound(out.variables.begin(),out.variables.end(),mapping[p].first)-out.variables.begin();
                const Integer flag=Integer(1)<<position;
                if(f.spectrum) {
                    if(bits.test(key,p)) {projected^=flag;sign=sign!=mapping[p].second;}
                } else {
                    const bool value=bits.test(key,p)!=mapping[p].second;
                    if((assigned&flag)!=0 && ((projected&flag)!=0)!=value) {valid=false;break;}
                    assigned|=flag; if(value) projected|=flag;
                }
            }
            if(valid) add(out.spectrum?*out.spectrum:out.entries,std::move(projected),sign?-value:value);
        }
        result.push_back(std::move(out));
    }
    // An isolated equality component still contributes one free binary coordinate.
    for(const auto& [v,node]:nodes) if(node.parent==v && !live.contains(v)) result.push_back({{v},{{0,1},{1,1}}});
    return result;
}
}
