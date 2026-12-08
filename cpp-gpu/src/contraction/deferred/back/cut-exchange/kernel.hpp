#pragma once
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/progress.hpp"
#include <functional>
namespace carrier::optimization {
template<class Layout,class MakePlan,class MakeLayout,class Work,class Fits,class TrialCount=std::identity>
void improve_cuts(const ContractionPlan::Scopes& original,ContractionPlan::Scopes& scopes,ContractionPlan& plan,std::vector<Integer>& cuts,Layout& arena,std::size_t& recovered,std::size_t& exchanged,std::size_t max_scope,MakePlan&& make_plan,MakeLayout&& layout,Work&& wall_work,Fits&& fits,Policy policy={},TrialCount trial_count={}) {
 using Scopes=ContractionPlan::Scopes;
    // Recover unnecessary cuts to a fixed point. The same live-arena bound is
    // applied to removal and exchange; total sliced work decides exchanges.
    auto try_cuts=[&](const std::vector<Integer>& candidate,bool require_improvement) {
        auto old_scopes=scopes;auto old_plan=plan;
        const Integer old_work=wall_work(plan,arena,cuts);
        scopes=original;for(const auto& cut:candidate) for(auto& scope:scopes) std::erase(scope,cut);
        plan=make_plan(scopes,{},0);
        auto alternative=make_plan(scopes,{},1);
        if(std::make_tuple(alternative.width(),alternative.work())<std::make_tuple(plan.width(),plan.work())) plan=std::move(alternative);
        if(plan.width()<=max_scope) {
            auto trial=layout(scopes,plan);
            if(fits(trial) && (require_improvement?wall_work(plan,trial,candidate)<old_work:wall_work(plan,trial,candidate)<=old_work)) {
                cuts=candidate;arena=std::move(trial);return true;
            }
        }
        scopes=std::move(old_scopes);plan=std::move(old_plan);return false;
    };
    {
    ProgressScope recovery("cpu.contraction.cut_recovery");
    bool improved=true;
    while(improved) {
        improved=false;
        for(std::size_t i=0;i<cuts.size();++i) {
            if(!trial_count(1)) return;
            auto candidate=cuts;candidate.erase(candidate.begin()+i);
            if(try_cuts(candidate,false)) {++recovered;improved=true;break;}
        }
    }
    }
    // An exchange neighbourhood, then recover again on the next pass.
    // Strictly decreasing work prevents cycling.
    bool improved=true;
    while(improved && !cuts.empty()) {
        improved=false;
        const auto candidates=plan.largest_scope();
        struct Exchange {std::vector<Integer> cuts;Scopes scopes;ContractionPlan plan;Layout arena;};
        const auto neighbourhood=cuts.size()*candidates.size();
        const auto count=trial_count(neighbourhood);
        if(!count) break;
        ProgressScope round("cpu.contraction.cut_exchange_candidates",count);
        std::vector<std::optional<Exchange>> trials(count);
        const Integer current_work=wall_work(plan,arena,cuts);
        Parallel::for_each_cooperative(trials.size(),1,[&](std::size_t sample) {
            const auto index=sample*neighbourhood/count;
            const auto i=index/candidates.size();const auto& variable=candidates[index%candidates.size()];
            if(std::find(cuts.begin(),cuts.end(),variable)!=cuts.end()) return;
            Exchange trial;trial.cuts=cuts;trial.cuts[i]=variable;trial.scopes=original;
            for(const auto& cut:trial.cuts) for(auto& scope:trial.scopes) std::erase(scope,cut);
            trial.plan=make_plan(trial.scopes,{},0);auto alternative=make_plan(trial.scopes,{},1);
            if(std::make_tuple(alternative.width(),alternative.work())<std::make_tuple(trial.plan.width(),trial.plan.work())) trial.plan=std::move(alternative);
            if(trial.plan.width()<=max_scope) {
                trial.arena=layout(trial.scopes,trial.plan);
                if(fits(trial.arena) && wall_work(trial.plan,trial.arena,trial.cuts)<current_work) trials[sample]=std::move(trial);
            }
            round.completed();
        },policy);
        std::optional<std::size_t> best;
        for(std::size_t i=0;i<trials.size();++i) if(trials[i] && (!best || wall_work(trials[i]->plan,trials[i]->arena,trials[i]->cuts)<wall_work(trials[*best]->plan,trials[*best]->arena,trials[*best]->cuts))) best=i;
        if(best) {
            auto& trial=*trials[*best];cuts=std::move(trial.cuts);scopes=std::move(trial.scopes);
            plan=std::move(trial.plan);arena=std::move(trial.arena);++exchanged;improved=true;
        }
        if(improved) for(std::size_t i=0;i<cuts.size();) {
            if(!trial_count(1)) return;
            auto candidate=cuts;candidate.erase(candidate.begin()+i);
            if(try_cuts(candidate,false)) ++recovered;else ++i;
        }
    }
}
}
