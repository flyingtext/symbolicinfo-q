#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <deque>
#include <memory>
namespace carrier::optimization {
inline bool same_gpu_shape(const ConditionedComputeGraph& a,const ConditionedComputeGraph& b){
 return a.cells==b.cells && a.cut_count==b.cut_count && a.inputs==b.inputs && a.steps==b.steps && a.roots==b.roots && a.outer==b.outer;
}
inline ConditionedComputeGraph gpu_shape(const ConditionedComputeGraph& graph){
 ConditionedComputeGraph shape;shape.cells=graph.cells;shape.cut_count=graph.cut_count;shape.inputs=graph.inputs;shape.steps=graph.steps;shape.roots=graph.roots;shape.outer=graph.outer;return shape;
}
template<class Packed> class PreparedGpuTopology final : public StageAction<Semantic::deferred,Engine::contraction> {
 struct Entry {ConditionedComputeGraph shape;Packed packed;};
 std::deque<Entry> cache_;std::optional<Packed> uncached_;
public:
 template<class Build> const Packed& get(const ConditionedComputeGraph& graph,Build build){
  if(!graph.optimizations.enabled("0092")){uncached_=build();return *uncached_;}
  for(auto& entry:cache_)if(same_gpu_shape(entry.shape,graph))return entry.packed;
  auto packed=build();if(cache_.size()>=4)cache_.pop_front();
  cache_.push_back({gpu_shape(graph),std::move(packed)});return cache_.back().packed;
 }
};
template<class Plan> class PreparedGpuPlans final : public StageAction<Semantic::deferred,Engine::contraction> {
 std::vector<std::shared_ptr<Plan>> plans_;std::uint32_t next_id_=1;
public:
 template<class Build> std::shared_ptr<Plan> get(const ConditionedComputeGraph& graph,ComputeStatistics& stats,Build build){
  const bool enabled=graph.optimizations.enabled("0092");
  if(enabled)for(auto& cached:plans_)if(same_gpu_shape(cached->shape,graph)){++stats.sliced_plan_hits;return cached;}
  auto plan=std::make_shared<Plan>();plan->packed=build();plan->id=next_id_++;plan->shape=gpu_shape(graph);
  if(enabled){if(plans_.size()==4)plans_.erase(plans_.begin());plans_.push_back(plan);}
  ++stats.sliced_plan_builds;return plan;
 }
};
class PreparedGpuBindings final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 template<class Generation,class Create> static bool refresh(const Policy& policy,Generation generation,Generation& previous,Create create){
  if(policy.enabled("0092") && previous==generation)return false;
  create();previous=generation;return true;
 }
};
}
