#include "carrier/common/execution/run_telemetry.hpp"
#include "contraction/deferred/back/exact-slicing-workspace/strategy.hpp"
#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "contraction/deferred/back/slice-memo-outer-contraction/proxy.hpp"
#include "contraction/deferred/back/outer/strategy.hpp"
#include "contraction/deferred/middle/memo-aware-slice-ranking/strategy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <functional>
#include "carrier/contraction/deferred/middle/lifting/factor_network_compiler.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
std::optional<std::vector<AdaptiveFactor>> ContractionPlan::sliced(
    const std::vector<AdaptiveFactor>& factors,const RepresentationPolicy& policy,
    const std::set<Integer>& retained,std::size_t max_scope,std::size_t memo_units,
    const Integer& workspace_bytes,ConditioningStats* statistics,bool allow_granular) {
    ProgressScope stage("contraction.exact_sliced_sum");
    const optimization::NumericBitOperations bits(policy.optimizations);
    if(statistics) *statistics={};
    if(memo_units==0) return {};
    if(allow_granular) {
        FactorNetworkOptions options;options.mode=FactorNetworkOptions::configured_mode();options.max_scope=max_scope;options.memo_units=memo_units;
        if(workspace_bytes>0) options.workspace_bytes=workspace_bytes>std::numeric_limits<std::size_t>::max()?std::numeric_limits<std::size_t>::max():workspace_bytes.convert_to<std::size_t>();
        if(auto result=FactorNetworkCompiler::attempt(factors,retained,options,policy)) {
            if(statistics) {statistics->granular_carriers=result->report.carriers;statistics->granular_splits=result->report.splits;}
            return result->materialized();
        }
    }
    Scopes scopes;
    for(const auto& factor:factors) scopes.push_back(factor.variables());
    auto plan=ProgressScope::run("cpu.contraction.exact_plan",[&]{return compile(scopes,retained,policy.optimizations);});
    std::set<Integer> cuts;
    auto fits=[&](const ContractionPlan& candidate) {
        return candidate.width()<=max_scope && (workspace_bytes==0 || candidate.workspace_bytes()<=workspace_bytes);
    };
    const auto& ranking=optimization::slice_ranking(policy.optimizations);
    auto estimated_work=[&](const ContractionPlan& candidate,const Scopes& remaining,const std::set<Integer>& selected) {
        return ranking.execute({candidate,remaining,selected,factors,policy.optimizations.enabled("0009")?memo_units:0,workspace_bytes});
    };
    const optimization::ConditioningWorkspacePolicy workspace_policy(policy.optimizations);
    auto make_plan=[&](const Scopes& input){return compile(input,retained,policy.optimizations);};
    const bool prepared=ProgressScope::run("cpu.contraction.exact_cut_search",[&] {
        return workspace_policy.adaptive()
        ?optimization::ExactConditioningWorkspace::prepare(factors,retained,scopes,plan,cuts,fits,estimated_work,make_plan)
        :optimization::SequentialConditioningWorkspace::prepare(retained,scopes,plan,cuts,fits,make_plan);
    });
    if(!prepared)return {};
    if(cuts.empty()) return plan.execute(factors,policy);
    plan.record_plan(factors,"exact_sliced",cuts.size());
    RunTelemetry::cpu_contraction();
    const std::vector<Integer> cut_variables(cuts.begin(),cuts.end());
    const auto count=factors.size()+plan.steps_.size();
    std::vector<std::vector<Integer>> dependencies(count);
    Scopes node_scopes=scopes;
    for(std::size_t i=0;i<factors.size();++i)
        std::set_intersection(factors[i].variables().begin(),factors[i].variables().end(),cuts.begin(),cuts.end(),std::back_inserter(dependencies[i]));
    for(std::size_t i=0;i<count;++i) {
        if(i>=factors.size()) {
            const auto& step=plan.steps_[i-factors.size()];
            std::vector<Integer> scope;
            for(auto input:step.inputs) {
                dependencies[i]=tensor_detail::joined(dependencies[i],dependencies[input]);
                scope=tensor_detail::joined(scope,node_scopes[input]);
            }
            std::erase(scope,step.variable);node_scopes.push_back(std::move(scope));
        }
    }
    const optimization::OuterContraction outer_strategy(policy.optimizations);
    const auto outer=outer_strategy.prepare_exact(plan.outputs_,dependencies,node_scopes,retained,memo_units);
    const bool use_outer=bool(outer);
    const Integer available=Integer(memo_units)-(outer?outer->units:Integer(0));
    const Integer assignments=Integer(1)<<cuts.size();
    const Integer memory_workers=workspace_bytes==0?Integer(Parallel::concurrency()):
        std::max(Integer(1),Integer(workspace_bytes/std::max(Integer(1),plan.workspace_bytes())));
    const std::size_t workers=use_outer?1:detail::index(std::min({assignments,Integer(Parallel::concurrency()),memory_workers}));
    const optimization::ConditioningDependencyMemo memo(dependencies,node_scopes,cut_variables,available,workers,policy.optimizations);
    using Workspace=optimization::ConditioningDependencyMemo::Workspace;
    auto evaluate=[&](auto&& self,std::size_t node,const Integer& assignment,Workspace& workspace)->AdaptiveFactor {
        const auto key=memo.key(node,assignment);
        return memo.get(node,key,workspace,[&] {
        AdaptiveFactor value(Factor{{},{{0,1}}},policy.optimizations);
        if(node<factors.size()) {
            value=factors[node].with_optimizations(policy.optimizations);
            for(std::size_t i=0;i<dependencies[node].size();++i) value=value.conditioned(dependencies[node][i],bits.test(key,i),policy.optimizations);
        } else {
            const auto& step=plan.steps_[node-factors.size()];
            std::vector<AdaptiveFactor> inputs;
            for(auto input:step.inputs) inputs.push_back(self(self,input,assignment,workspace));
            if(auto dense=DenseContraction::apply(inputs,step.variable,policy)) value=std::move(*dense);
            else {
                for(const auto& input:inputs) value=value.multiplied(input,policy);
                value=value.summed(step.variable,policy);
            }
        }
        return value;
        });
    };
    if(!use_outer) {
        ProgressScope execution("cpu.contraction.exact_assignments",0,true,"assignments",assignments.str());
        // Low Gray positions change most often: assign the cheapest dependency
        // cones first. Each worker owns a contiguous ordinal range and workspace.
        const optimization::ConditioningSchedule schedule(policy.optimizations);
        const auto order=schedule.order(dependencies,node_scopes,cut_variables);
        std::vector<std::optional<AdaptiveFactor>> sums(workers);
        std::vector<ConditioningStats> reports(workers);
        Parallel::for_each(workers,1,[&](std::size_t worker) {
            auto workspace=memo.workspace();
            AdaptiveFactor sum(Factor{{},{}},policy.optimizations);
            const auto [begin,end]=optimization::ConditioningSchedule::range(assignments,worker,workers);
            ProgressScope::Batch progress(execution);
            for(Integer ordinal=begin;ordinal<end;++ordinal) {
                const Integer assignment=schedule.assignment(ordinal,order);
                AdaptiveFactor product(Factor{{},{{0,1}}},policy.optimizations);
                for(auto root:plan.outputs_) product=product.multiplied(evaluate(evaluate,root,assignment,workspace),policy);
                sum=sum.added(product,policy.optimizations);++workspace.stats.assignments;
                if(schedule.gray() && ordinal!=begin) ++workspace.stats.gray_transitions;
                progress.completed();
            }
            progress.flush();
            workspace.stats.workers=1;reports[worker]=workspace.stats;sums[worker]=std::move(sum);
        },policy.optimizations);
        AdaptiveFactor sum(Factor{{},{}},policy.optimizations);
        for(std::size_t worker=0;worker<workers;++worker) {
            sum=sum.added(*sums[worker],policy.optimizations);
            if(statistics) {
                statistics->assignments+=reports[worker].assignments;
                statistics->evaluated_nodes+=reports[worker].evaluated_nodes;
                statistics->reused_nodes+=reports[worker].reused_nodes;
                statistics->workers+=reports[worker].workers;
                statistics->gray_transitions+=reports[worker].gray_transitions;
            }
        }
        return std::vector<AdaptiveFactor>{std::move(sum)};
    }
    auto workspace=memo.workspace();
    return optimization::OuterContraction::contract_exact(*outer,plan.outputs_,dependencies,cut_variables,workspace,evaluate,policy,statistics);
}
}
