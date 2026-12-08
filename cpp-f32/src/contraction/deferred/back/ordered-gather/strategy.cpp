#include "contraction/deferred/back/csr-gather/strategy.hpp"
#include "contraction/deferred/back/ordered-gather/strategy.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
std::vector<Factor> WholeBondGather::execute(OrderedGatherRequest request) const {
    const auto& graph=request.graph;const auto& retained=request.retained;
    const auto max_axes=request.max_axes;auto* stats=request.stats;
    const auto& policy=request.policy;
    if(stats) *stats={};
    std::vector<std::optional<Factor>> slots;
    for(const auto& f:graph.factors()) slots.emplace_back(f);
    std::map<Integer,std::set<std::size_t>> incidence;
    for(std::size_t i=0;i<slots.size();++i) for(const auto& v:slots[i]->variables) incidence[v].insert(i);
    std::vector<bool> done(graph.gathers().size());
    for(;;) {
        std::size_t selected=done.size();std::vector<std::size_t> inputs;std::vector<Integer> scope;
        for(std::size_t i=0;i<done.size();++i) if(!done[i]) {
            const auto& site=graph.gathers()[i];
            if(!slots[site.factor] || site.input.empty()) {done[i]=true;continue;}
            bool forbidden=false;for(const auto& v:site.input) forbidden|=retained.contains(v);
            if(forbidden) {done[i]=true;continue;}
            std::vector<std::size_t> ids;std::vector<Integer> joined=site.input;joined.push_back(site.wire);
            std::sort(joined.begin(),joined.end());
            std::set<std::size_t> touching;
            for(const auto& v:site.input) if(auto it=incidence.find(v);it!=incidence.end()) touching.insert(it->second.begin(),it->second.end());
            touching.erase(site.factor);
            for(auto j:touching) {
                auto vars=slots[j]->variables;std::sort(vars.begin(),vars.end());
                joined=tensor_detail::joined(joined,vars);ids.push_back(j);
            }
            if(joined.size()>max_axes || joined.size()>=std::numeric_limits<std::size_t>::digits) continue;
            if(selected==done.size() || joined.size()<scope.size()) {selected=i;inputs=std::move(ids);scope=std::move(joined);}
        }
        if(selected==done.size()) break;
        const auto& site=graph.gathers()[selected];done[selected]=true;
        std::vector<Integer> output;
        for(const auto& v:scope) if(std::find(site.input.begin(),site.input.end(),v)==site.input.end()) output.push_back(v);
        auto right=site.output;std::sort(right.begin(),right.end());output=tensor_detail::joined(output,right);
        if(output.size()>max_axes) {if(stats) ++stats->declined;continue;}
        std::vector<AdaptiveFactor> factors;for(auto i:inputs) factors.emplace_back(*slots[i],request.policy);
        bool used_csr=false;
        auto result=optimization::gather_strategy(policy).execute({site,scope,output,factors,&used_csr});
        if(stats && used_csr)++stats->csr_steps;
        const auto count=std::size_t(1)<<scope.size();
        auto release=[&](std::size_t i) {for(const auto& v:slots[i]->variables) incidence[v].erase(i);slots[i].reset();};
        release(site.factor);for(auto i:inputs) release(i);
        for(const auto& v:result.variables) incidence[v].insert(slots.size());
        slots.emplace_back(std::move(result));
        if(stats) {++stats->steps;stats->cells+=count;}
    }
    if(stats) for(bool finished:done) if(!finished) ++stats->declined;
    std::vector<Factor> result;for(auto& f:slots) if(f) result.push_back(std::move(*f));return result;
}
std::vector<Factor> PreserveBondFactors::execute(OrderedGatherRequest request) const {
    if(request.stats)*request.stats={};
    return request.graph.factors();
}
}
