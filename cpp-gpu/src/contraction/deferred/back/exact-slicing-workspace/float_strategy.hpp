#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/execution/progress.hpp"
#include <limits>
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <optional>
#include <set>
#include <tuple>
#include <vector>
namespace carrier::optimization {
class FloatCutSearchBudget {
    bool large_;
    std::size_t remaining_=64;
public:
    explicit FloatCutSearchBudget(std::size_t steps):large_(steps>256) {}
    bool large() const {return large_;}
    std::size_t candidate_limit() const {
        return large_?8:std::numeric_limits<std::size_t>::max();
    }
    std::size_t take(std::size_t requested) {
        if(!large_) return requested;
        const auto count=std::min(requested,remaining_);
        remaining_-=count;
        return count;
    }
};
class FloatConditioningWorkspace final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    template<class Scopes,class Plan,class Layout,class LayoutFn,class Fits,class Greedy>
    static bool prepare(Scopes& scopes,Plan& plan,Layout& arena,std::vector<Integer>& cuts,
                        std::size_t max_scope,LayoutFn layout,Fits fits,Greedy greedy,const Policy& policy,
                        std::size_t candidate_limit) {
    for(;;) {
        if(plan.width()<=max_scope) {
            arena=layout(scopes,plan);
            if(fits(arena)) break;
        }
        const auto candidates=plan.largest_scope();
        if(candidates.empty()) return false;
        // Sample the whole widest scope when full replanning is expensive.
        const auto count=std::min(candidates.size(),candidate_limit);
        auto variable=[&](std::size_t index)->const Integer& {
            return candidates[index*candidates.size()/count];
        };
        ProgressScope progress("cpu.contraction.cut_candidates",count);
        std::vector<std::optional<Plan>> trials(count);
        Parallel::for_each_cooperative(count,1,[&](std::size_t index) {
            auto reduced=scopes;
            for(auto& scope:reduced) std::erase(scope,variable(index));
            // Parallel cut search; inner order search must not create nested pools.
            auto candidate=greedy(reduced,{},0);
            auto fill=greedy(reduced,{},1);
            if(std::make_tuple(fill.width(),fill.work())<std::make_tuple(candidate.width(),candidate.work())) candidate=std::move(fill);
            trials[index]=std::move(candidate);
            progress.completed();
        },policy);
        std::size_t best=0;
        for(std::size_t i=1;i<trials.size();++i)
            if(std::make_tuple(trials[i]->width(),trials[i]->work())<std::make_tuple(trials[best]->width(),trials[best]->work())) best=i;
        cuts.push_back(variable(best));
        for(auto& scope:scopes) std::erase(scope,cuts.back());
        plan=std::move(*trials[best]);
        ProgressScope::note("cpu.contraction.cut_prepare",[&](auto& log) {
            log<<" cuts="<<cuts.size()<<" width="<<plan.width()<<" candidates="<<count;
        });
    }
        return true;
    }
    template<class Scopes,class Plan,class Layout,class LayoutFn,class Fits,class Work,class Greedy,class TrialCount>
    static void improve(Scopes& scopes,Plan& plan,Layout& arena,std::vector<Integer>& cuts,
                        std::size_t max_scope,LayoutFn layout,Fits fits,Work wall_work,Greedy greedy,const Policy& policy,TrialCount trial_count) {
    ProgressScope progress("cpu.contraction.cut_improve");
    for(;;) {
        const auto candidates=plan.largest_scope();
        struct Candidate {Scopes scopes;Plan plan;Layout arena;std::vector<Integer> cuts;};
        const auto count=trial_count(candidates.size());
        if(!count) break;
        std::vector<std::optional<Candidate>> trials(count);
        const auto current=wall_work(plan,arena,cuts);
        ProgressScope round("cpu.contraction.cut_improve_candidates",count);
        Parallel::for_each_cooperative(count,1,[&](std::size_t index) {
            const auto i=index*candidates.size()/count;
            Candidate t;t.scopes=scopes;t.cuts=cuts;t.cuts.push_back(candidates[i]);
            for(auto& scope:t.scopes) std::erase(scope,candidates[i]);
            t.plan=greedy(t.scopes,{},0);auto other=greedy(t.scopes,{},1);
            if(std::make_tuple(other.width(),other.work())<std::make_tuple(t.plan.width(),t.plan.work())) t.plan=std::move(other);
            if(t.plan.width()<=max_scope) {
                t.arena=layout(t.scopes,t.plan);
                if(fits(t.arena) && wall_work(t.plan,t.arena,t.cuts)<current) trials[index]=std::move(t);
            }
            round.completed();
        },policy);
        std::optional<std::size_t> best;
        for(std::size_t i=0;i<trials.size();++i) if(trials[i] && (!best ||
            wall_work(trials[i]->plan,trials[i]->arena,trials[i]->cuts)<wall_work(trials[*best]->plan,trials[*best]->arena,trials[*best]->cuts))) best=i;
        if(!best) break;
        cuts=std::move(trials[*best]->cuts);scopes=std::move(trials[*best]->scopes);
        plan=std::move(trials[*best]->plan);arena=std::move(trials[*best]->arena);
    }
    }

};
class SequentialFloatWorkspace final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    template<class Scopes,class Plan,class Layout,class LayoutFn,class Fits,class Compile>
    static bool prepare(Scopes& scopes,Plan& plan,Layout& arena,std::vector<Integer>& cuts,
                        std::size_t max_scope,LayoutFn layout,Fits fits,Compile compile) {
        std::set<Integer> candidates;
        for(const auto& scope:scopes)candidates.insert(scope.begin(),scope.end());
        auto fits_plan=[&] {
            if(plan.width()>max_scope)return false;
            arena=layout(scopes,plan);
            return fits(arena);
        };
        for(const auto& variable:candidates) {
            if(fits_plan())return true;
            cuts.push_back(variable);
            for(auto& scope:scopes)std::erase(scope,variable);
            plan=compile(scopes);
        }
        return fits_plan();
    }
};

}
