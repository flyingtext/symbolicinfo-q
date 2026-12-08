#include "contraction/deferred/middle/support-propagation/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <deque>
#include "carrier/common/execution/parallel.hpp"

namespace carrier::optimization {
std::vector<Factor> SupportPropagation::execute(SupportRequest request) const {
    const auto& source=request.factors;
    const NumericBitOperations bits(request.policy);

    using namespace tensor_detail;
    auto factors=source;
    std::map<Integer,std::vector<std::size_t>> incidence;
    std::map<Integer,bool> fixed;
    std::deque<std::size_t> queue;
    std::vector<bool> queued(factors.size(),true);
    Parallel::for_each(factors.size(),16,[&](std::size_t i){if(!factors[i].spectrum) factors[i]=canonical_factor(factors[i],bits);},request.policy);
    for(std::size_t i=0;i<factors.size();++i) {
        const auto& f=factors[i];
        for(const auto& v:f.variables) incidence[v].push_back(i);
        queue.push_back(i);
    }
    while(!queue.empty()) {
        const auto index=queue.front(); queue.pop_front(); queued[index]=false;
        auto& f=factors[index];
        for(std::size_t p=f.variables.size();p>0;--p) {
            auto known=fixed.find(f.variables[p-1]);
            if(known==fixed.end()) continue;
            auto& entries=f.spectrum?*f.spectrum:f.entries;
            std::map<Integer,Number> projected;
            for(const auto& [key,value]:entries) {
                if(f.spectrum) add(projected,erase_bit(key,p-1),bits.test(key,p-1)&&known->second?-value:value);
                else if(bits.test(key,p-1)==known->second) add(projected,erase_bit(key,p-1),value);
            }
            entries=std::move(projected); f.variables.erase(f.variables.begin()+p-1);
        }
        if(f.spectrum) {
            if(f.spectrum->empty()) return {Factor{{},{}}};
            continue;
        }
        if(f.entries.empty()) return {Factor{{},{}}};
        Integer common=(Integer(1)<<f.variables.size())-1, any=0;
        if(f.entries.size()>=16384 && Parallel::concurrency()>1) {
            std::vector<const Integer*> keys;keys.reserve(f.entries.size());for(const auto& [key,value]:f.entries) {(void)value;keys.push_back(&key);}
            const auto workers=std::min(Parallel::concurrency(),keys.size()/4096);
            std::vector<std::pair<Integer,Integer>> bounds(workers,{common,0});
            Parallel::for_each(workers,1,[&](std::size_t w) {
                for(std::size_t i=w*keys.size()/workers;i<(w+1)*keys.size()/workers;++i) {bounds[w].first&=*keys[i];bounds[w].second|=*keys[i];}
            },request.policy);
            for(const auto& [lo,hi]:bounds) {common&=lo;any|=hi;}
        } else for(const auto& [key,value]:f.entries) {(void)value;common&=key;any|=key;}
        for(std::size_t p=0;p<f.variables.size();++p) {
            if(bits.test(common,p)!=bits.test(any,p)) continue;
            const auto variable=f.variables[p]; const bool value=bits.test(common,p);
            auto [it,inserted]=fixed.emplace(variable,value);
            if(!inserted && it->second!=value) return {Factor{{},{}}};
            if(inserted) for(auto neighbor:incidence[variable]) if(!queued[neighbor]) {
                queue.push_back(neighbor); queued[neighbor]=true;
            }
        }
    }
    // Keep the fixed axes alive exactly once, including retained physical outputs.
    for(const auto& [variable,value]:fixed) factors.push_back({{variable},{{Integer(value),1}}});
    return factors;
}
}
