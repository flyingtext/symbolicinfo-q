#include "contraction/deferred/middle/memo-aware-slice-ranking/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
Integer MemoConditioningRanking::execute(ConditioningRankingRequest r) const {
 const auto& candidate=r.candidate;const auto& remaining=r.remaining;const auto& selected=r.selected;
 const auto& factors=r.factors;const auto memo_units=r.memo_units;const auto& workspace_bytes=r.workspace_bytes;
        const Integer assignments=Integer(1)<<selected.size();
        ContractionPlan::Scopes dependencies(remaining.size()),shape=remaining;
        std::vector<Integer> work(remaining.size(),Integer(1));
        for(std::size_t i=0;i<remaining.size();++i)
            std::set_intersection(factors[i].variables().begin(),factors[i].variables().end(),selected.begin(),selected.end(),std::back_inserter(dependencies[i]));
        for(const auto& step:candidate.steps_) {
            std::vector<Integer> deps,scope;
            for(auto input:step.inputs) {deps=tensor_detail::joined(deps,dependencies[input]);scope=tensor_detail::joined(scope,shape[input]);}
            work.emplace_back((Integer(1)<<scope.size())*step.inputs.size());std::erase(scope,step.variable);
            dependencies.push_back(std::move(deps));shape.push_back(std::move(scope));
        }
        struct Saving {Integer cells,saved;};std::vector<Saving> choices;Integer total=0;
        for(std::size_t i=0;i<work.size();++i) {
            total+=assignments*work[i];const Integer slots=Integer(1)<<dependencies[i].size();
            const Integer cells=slots*(Integer(2)<<shape[i].size());
            const Integer traffic=(assignments+slots)*(Integer(1)<<shape[i].size());
            const Integer saved=(assignments-slots)*work[i]*8-traffic;
            if(slots<assignments && cells<=memo_units && saved>0) choices.push_back({cells,saved/8});
        }
        std::stable_sort(choices.begin(),choices.end(),[](const auto& a,const auto& b){return a.saved*b.cells>b.saved*a.cells;});
        // Reserve half for recent values/outer tables and account for private workers.
        const Integer workers=std::min(Integer(Parallel::concurrency()),assignments);
        Integer available=Integer(memo_units)/(2*workers);
        for(const auto& choice:choices) if(choice.cells<=available) {available-=choice.cells;total-=choice.saved;}
        return total;
}
Integer UncachedConditioningRanking::execute(ConditioningRankingRequest r) const {
 return (Integer(1)<<r.selected.size())*(r.candidate.work()+r.remaining.size());
}
}
