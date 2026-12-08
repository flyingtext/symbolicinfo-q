#include "contraction/deferred/middle/functional-constraint-propagation/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <array>
namespace carrier::optimization {
namespace {
using namespace tensor_detail;
Number value_at(const Factor& f,const Integer& key) {
    auto it=f.entries.find(key); return it==f.entries.end()?Number(0):it->second;
}
void remove_redundant(Factor& f,const NumericBitOperations& bits) {
    for(std::size_t p=f.variables.size();p-->0;) {
        bool equal=true;
        for(const auto& [key,value]:f.entries)
            if(value!=value_at(f,key^(Integer(1)<<p))) {equal=false;break;}
        if(!equal) continue;
        std::map<Integer,Number> entries;
        for(const auto& [key,value]:f.entries) if(!bits.test(key,p)) entries.emplace(erase_bit(key,p),value);
        f.variables.erase(f.variables.begin()+p); f.entries=std::move(entries);
    }
}
}
std::vector<Factor> FunctionalPropagation::execute(FunctionalRequest request) const {
    auto factors=std::move(request.factors);
    const NumericBitOperations bits(request.policy);
    const auto& retained=request.retained;

    for(auto& f:factors) if(!f.spectrum) f=canonical_factor(f,bits);
    for(;;) {
        bool changed=false;
        for(std::size_t defining=0;defining<factors.size()&&!changed;++defining) {
            const auto relation=factors[defining];
            if(relation.spectrum || (relation.variables.size()<3 || relation.variables.size()>4) || relation.entries.empty()) continue;
            for(std::size_t p=0;p<relation.variables.size()&&!changed;++p) {
                const Integer pivot=relation.variables[p];
                if(retained.contains(pivot)) continue;
                std::array<int,8> function; function.fill(-1); bool valid=true;
                for(const auto& [key,value]:relation.entries) if(!value.is_zero()) {
                    const auto input=detail::index(erase_bit(key,p)); const int output=bits.test(key,p);
                    if(function[input]>=0 && function[input]!=output) {valid=false;break;}
                    function[input]=output;
                }
                if(!valid) continue;
                auto inputs=relation.variables; inputs.erase(inputs.begin()+p);
                std::vector<std::size_t> affected;
                std::vector<std::vector<Integer>> scopes;
                Integer before=0,after=0; std::size_t width=0;
                std::set<Integer> previously_live;
                for(std::size_t i=0;i<factors.size();++i) if(std::binary_search(factors[i].variables.begin(),factors[i].variables.end(),pivot)) {
                    const auto& f=factors[i];
                    if(f.spectrum || f.variables.size()>12) {valid=false;break;}
                    affected.push_back(i); before+=Integer(1)<<f.variables.size(); width=std::max(width,f.variables.size());
                    previously_live.insert(f.variables.begin(),f.variables.end());
                    auto scope=joined(f.variables,inputs); scope.erase(std::lower_bound(scope.begin(),scope.end(),pivot));
                    after+=Integer(1)<<scope.size(); scopes.push_back(std::move(scope));
                }
                if(!valid || after>before || std::any_of(scopes.begin(),scopes.end(),[&](const auto& s){return s.size()>width;})) continue;
                std::vector<Factor> transformed;
                for(std::size_t j=0;j<affected.size();++j) {
                    const auto& original=factors[affected[j]]; Factor out{scopes[j],{}};
                    for(Integer key=0;key<(Integer(1)<<out.variables.size());++key) {
                        std::size_t input=0;
                        for(std::size_t k=0;k<inputs.size();++k)
                            if(bits.test(key,std::lower_bound(out.variables.begin(),out.variables.end(),inputs[k])-out.variables.begin())) input|=std::size_t(1)<<k;
                        Integer old=0;
                        for(std::size_t k=0;k<original.variables.size();++k) {
                            const auto& v=original.variables[k];
                            const bool selected=v==pivot ? function[input]==1 : bits.test(key,std::lower_bound(out.variables.begin(),out.variables.end(),v)-out.variables.begin());
                            if(selected) old|=Integer(1)<<k;
                        }
                        const auto value=value_at(original,old);
                        if(!value.is_zero()) out.entries.emplace(key,value);
                    }
                    remove_redundant(out,bits); transformed.push_back(std::move(out));
                }
                for(std::size_t j=0;j<affected.size();++j) factors[affected[j]]=std::move(transformed[j]);
                previously_live.erase(pivot);
                for(const auto& f:factors) for(const auto& v:f.variables) previously_live.erase(v);
                for(const auto& v:previously_live) factors.push_back({{v},{{0,1},{1,1}}});
                changed=true;
            }
        }
        if(!changed) return factors;
    }
}
}
