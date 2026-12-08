#pragma once
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <algorithm>
#include <map>
namespace carrier::optimization {
// Each worker owns its cache. Dependency projection also supplies the semantic
// conditioning key when memoization is disabled.
class ConditioningDependencyMemo final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
 NumericBitOperations bits_;
 std::vector<bool> selected_,recent_;
 std::vector<std::vector<std::size_t>> positions_;
public:
 struct Workspace {
  std::vector<std::map<Integer,AdaptiveFactor>> memo;
  std::vector<std::optional<AdaptiveFactor>> values;
  std::vector<Integer> keys;
  ContractionPlan::ConditioningStats stats;
  explicit Workspace(std::size_t count):memo(count),values(count),keys(count){}
 };
 ConditioningDependencyMemo(const ContractionPlan::Scopes& dependencies,const ContractionPlan::Scopes& node_scopes,
   const std::vector<Integer>& cut_variables,const Integer& available,std::size_t workers,const Policy& policy)
   :enabled_(policy.enabled("0009")),bits_(policy),selected_(dependencies.size()),recent_(dependencies.size()),positions_(dependencies.size()) {
  const auto count=dependencies.size();
  for(std::size_t node=0;node<count;++node)for(const auto& variable:dependencies[node])
   positions_[node].push_back(std::lower_bound(cut_variables.begin(),cut_variables.end(),variable)-cut_variables.begin());
  if(!enabled_)return;
    struct Candidate {std::size_t node;Integer cost,saved;};
    std::vector<Candidate> candidates;
    for(std::size_t node=0;node<count;++node) {
        const Integer slots=Integer(1)<<dependencies[node].size();
        const Integer cost=slots*(Integer(2)<<node_scopes[node].size());
        const Integer assignments=Integer(1)<<cut_variables.size();
        const Integer saved=((assignments-slots)*8-(assignments+slots))*(Integer(1)<<node_scopes[node].size());
        if(cost<=available && saved>0) candidates.push_back({node,cost,saved});
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b) {
        return a.saved*b.cost>b.saved*a.cost;
    });
    const Integer local_budget=available/workers;
    Integer reserved=0;
    // Worker-private recent values accelerate Gray transitions. They share the
    // explicit memo budget with full dependency tables, rather than multiplying it.
    for(const auto& candidate:candidates) {
        const Integer cost=Integer(2)<<node_scopes[candidate.node].size();
        if(reserved+cost<=local_budget/2) {recent_[candidate.node]=true;reserved+=cost;}
    }
    for(const auto& candidate:candidates) if(reserved+candidate.cost<=local_budget) {
        selected_[candidate.node]=true;reserved+=candidate.cost;
    }
 }
 Workspace workspace() const{return Workspace(enabled_?positions_.size():0);}
 Integer key(std::size_t node,const Integer& assignment) const {
  Integer result=0;
  for(std::size_t i=0;i<positions_[node].size();++i)
   if(bits_.test(assignment,positions_[node][i]))bits_.set(result,i);
  return result;
 }
 template<class Compute> AdaptiveFactor get(std::size_t node,const Integer& key,Workspace& workspace,Compute&& compute) const {
  if(enabled_) {
   if(recent_[node] && workspace.values[node] && workspace.keys[node]==key){++workspace.stats.reused_nodes;return *workspace.values[node];}
   if(selected_[node])if(auto it=workspace.memo[node].find(key);it!=workspace.memo[node].end()){++workspace.stats.reused_nodes;return it->second;}
  }
  ++workspace.stats.evaluated_nodes;
  auto value=compute();
  if(enabled_){
   if(selected_[node])workspace.memo[node].emplace(key,value);
   if(recent_[node]){workspace.values[node]=value;workspace.keys[node]=key;}
  }
  return value;
 }
};
}
