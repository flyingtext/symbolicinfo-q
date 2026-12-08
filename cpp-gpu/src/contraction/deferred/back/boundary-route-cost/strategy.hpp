#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <tuple>
#include <set>
namespace carrier::optimization {
using BoundaryRouteScore=std::tuple<std::size_t,Integer,Integer>;
using BoundaryRouteStrategy=Strategy<Semantic::deferred,Engine::contraction,const ContractionPlan&,BoundaryRouteScore>;
class ExecutionBoundaryCost final : public BoundaryRouteStrategy {
public: BoundaryRouteScore execute(const ContractionPlan& plan) const override {return {plan.width(),plan.execution_cost(),plan.workspace_bytes()};}
};
class WidthBoundaryCost final : public BoundaryRouteStrategy {
public: BoundaryRouteScore execute(const ContractionPlan& plan) const override {return {plan.width(),0,0};}
};
inline BoundaryRouteScore boundary_route_score(const ContractionPlan::Scopes& scopes,const Policy& policy) {
 const auto plan=ContractionPlan::preview(scopes,{},std::numeric_limits<std::size_t>::max(),policy);
 static const ExecutionBoundaryCost optimized;static const WidthBoundaryCost reference;
 const BoundaryRouteStrategy& strategy=policy.enabled("0045")?static_cast<const BoundaryRouteStrategy&>(optimized):reference;
 return strategy.execute(plan);
}
inline BoundaryRouteScore boundary_route_score(const FactorGraph& graph,const Policy& policy) {
 const std::set<Integer> outputs(graph.outputs().begin(),graph.outputs().end());
 ContractionPlan::Scopes shapes;
 for(const auto& factor:graph.factors()) {
  std::vector<Integer> scope;
  for(const auto& v:factor.variables)if(!outputs.contains(v))scope.push_back(v);
  shapes.push_back(std::move(scope));
 }
 return boundary_route_score(shapes,policy);
}
}
