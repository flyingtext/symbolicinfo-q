#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/execution/progress.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <optional>
#include <set>
#include <tuple>
namespace carrier::optimization {
class ConditioningWorkspacePolicy final : public StageAction<Semantic::deferred,Engine::contraction> {
    const bool adaptive_;
public:
    explicit ConditioningWorkspacePolicy(const Policy& policy):adaptive_(policy.enabled("0008")){}
    bool adaptive() const noexcept {return adaptive_;}
};
class ExactConditioningWorkspace final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    template<class Factors,class Scopes,class Plan,class Fits,class Rank,class Compile>
    static bool prepare(const Factors& factors,const std::set<Integer>& retained,
                        Scopes& scopes,Plan& plan,std::set<Integer>& cuts,
                        Fits fits,Rank estimated_work,Compile compile) {
    while(!fits(plan)) {
        const auto candidates=plan.largest_scope();
        const auto count=std::count_if(candidates.begin(),candidates.end(),[&](const auto& cut) {
            return !retained.contains(cut);
        });
        ProgressScope round("cpu.contraction.exact_cut_candidates",count);
        std::optional<Integer> selected;
        std::optional<Plan> selected_plan;
        std::optional<std::tuple<std::size_t,Integer,Integer>> best;
        // Compare actual conditioned plans, rather than only the cut's degree.
        for(const auto& cut:candidates) if(!retained.contains(cut)) {
            auto candidate_scopes=scopes;
            for(auto& scope:candidate_scopes) std::erase(scope,cut);
            auto candidate=compile(candidate_scopes);
            auto trial_cuts=cuts;trial_cuts.insert(cut);
            const auto score=std::make_tuple(candidate.width(),estimated_work(candidate,candidate_scopes,trial_cuts),candidate.workspace_bytes());
            if(!best || score<*best) {best=score;selected=cut;selected_plan=std::move(candidate);}
            round.completed();
        }
        if(!selected) return false;
        cuts.insert(*selected);
        for(auto& scope:scopes) std::erase(scope,*selected);
        plan=std::move(*selected_plan);
        ProgressScope::note("cpu.contraction.exact_cut_prepare",[&](auto& log) {
            log<<" cuts="<<cuts.size()<<" width="<<plan.width();
        });
    }
    if(cuts.empty()) return true;
    ProgressScope recovery("cpu.contraction.exact_cut_recovery");
    // Recover unnecessary cuts until no single removal preserves the target.
    for(bool changed=true;changed;) {
        changed=false;
        for(auto it=cuts.begin();it!=cuts.end();) {
            const Integer cut=*it;
            auto candidate_scopes=scopes;
            for(std::size_t i=0;i<factors.size();++i)
                if(std::binary_search(factors[i].variables().begin(),factors[i].variables().end(),cut)) {
                    auto& scope=candidate_scopes[i];scope.insert(std::lower_bound(scope.begin(),scope.end(),cut),cut);
                }
            auto candidate=compile(candidate_scopes);
            auto trial_cuts=cuts;trial_cuts.erase(cut);
            if(fits(candidate) && estimated_work(candidate,candidate_scopes,trial_cuts)<=estimated_work(plan,scopes,cuts)) {scopes=std::move(candidate_scopes);plan=std::move(candidate);it=cuts.erase(it);changed=true;}
            else ++it;
        }
    }
        return true;
    }
};
// Deterministic baseline: cut in label order, with no candidate ranking or
// recovery. It observes the same workspace predicate and retained variables.
class SequentialConditioningWorkspace final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    template<class Scopes,class Plan,class Fits,class Compile>
    static bool prepare(const std::set<Integer>& retained,Scopes& scopes,Plan& plan,
                        std::set<Integer>& cuts,Fits fits,Compile compile) {
        std::set<Integer> candidates;
        for(const auto& scope:scopes) for(const auto& variable:scope)
            if(!retained.contains(variable)) candidates.insert(variable);
        for(const auto& variable:candidates) {
            if(fits(plan)) return true;
            cuts.insert(variable);
            for(auto& scope:scopes) std::erase(scope,variable);
            plan=compile(scopes);
        }
        return fits(plan);
    }
};

}
