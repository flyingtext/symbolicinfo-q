#pragma once
#include "carrier/common/execution/progress.hpp"
#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier::optimization {
class OuterContraction final : public StageAction<Semantic::deferred,Engine::contraction> {
 Policy policy_;
 using Scopes=ContractionPlan::Scopes;
public:
 explicit OuterContraction(Policy policy):policy_(std::move(policy)){}

 struct ExactPlan {Scopes scopes;ContractionPlan plan;Integer units=0;};
 std::optional<ExactPlan> prepare_exact(const std::vector<std::size_t>& roots,const Scopes& dependencies,const Scopes& node_scopes,
     const std::set<Integer>& retained,std::size_t memo_units) const {
  if(!policy_.enabled("0072")) return {};
  ExactPlan candidate;
  for(auto root:roots)candidate.scopes.push_back(tensor_detail::joined(dependencies[root],node_scopes[root]));
  candidate.plan=ContractionPlan::compile(candidate.scopes,retained,policy_);
  candidate.units=(Integer(1)<<candidate.plan.width())*7;
  for(const auto& scope:candidate.scopes)candidate.units+=Integer(2)<<scope.size();
  if(candidate.units>memo_units)return {};
  return candidate;
 }
 template<class Workspace,class Evaluate>
 static std::vector<AdaptiveFactor> contract_exact(const ExactPlan& prepared,const std::vector<std::size_t>& roots_ids,
   const Scopes& dependencies,const std::vector<Integer>& cut_variables,Workspace& workspace,Evaluate evaluate,
   const RepresentationPolicy& policy,ContractionPlan::ConditioningStats* statistics) {
    const ConditioningSchedule schedule(policy.optimizations);
    const NumericBitOperations bits(policy.optimizations);
    Integer total_jobs=0;
    for(auto root:roots_ids) total_jobs+=Integer(1)<<dependencies[root].size();
    ProgressScope execution("cpu.contraction.exact_root_jobs",0,true,"root jobs",total_jobs.str());
    ProgressScope::Batch progress(execution);
    std::vector<AdaptiveFactor> roots;
    for(std::size_t r=0;r<roots_ids.size();++r) {
        const auto root=roots_ids[r];Factor table{prepared.scopes[r],{}};
        for(Integer ordinal=0;ordinal<(Integer(1)<<dependencies[root].size());++ordinal) {
            const Integer assignment=schedule.ordinal(ordinal);
            ++workspace.stats.assignments;
            if(schedule.gray() && ordinal!=0) ++workspace.stats.gray_transitions;
            const Integer global=tensor_detail::embed(assignment,dependencies[root],cut_variables,bits);
            const auto value=evaluate(evaluate,root,global,workspace);
            const Integer fixed=tensor_detail::embed(assignment,dependencies[root],table.variables,bits);
            for(Integer local=0;local<(Integer(1)<<value.variables().size());++local)
                tensor_detail::add(table.entries,fixed|tensor_detail::embed(local,value.variables(),table.variables,bits),value.at(local));
            progress.completed();
        }
        roots.emplace_back(AdaptiveFactor(table,policy.optimizations).optimized(policy));
    }
    progress.flush();
    if(statistics) {*statistics=workspace.stats;statistics->workers=1;}
    return ProgressScope::run("cpu.contraction.exact_root_reduce",[&]{return prepared.plan.execute(roots,policy);});
 }
};
}
