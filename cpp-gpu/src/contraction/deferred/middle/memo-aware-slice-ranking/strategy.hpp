#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
namespace carrier::optimization {
struct ConditioningRankingRequest {
 const ContractionPlan& candidate;const ContractionPlan::Scopes& remaining;const std::set<Integer>& selected;
 const std::vector<AdaptiveFactor>& factors;std::size_t memo_units;const Integer& workspace_bytes;
};
using ConditioningRankingStrategy=Strategy<Semantic::deferred,Engine::contraction,ConditioningRankingRequest,Integer>;
class MemoConditioningRanking final:public ConditioningRankingStrategy {public:Integer execute(ConditioningRankingRequest) const override;};
class UncachedConditioningRanking final:public ConditioningRankingStrategy {public:Integer execute(ConditioningRankingRequest) const override;};
inline const ConditioningRankingStrategy& slice_ranking(const Policy& p){static const MemoConditioningRanking memo;static const UncachedConditioningRanking raw;return p.enabled("0036")?static_cast<const ConditioningRankingStrategy&>(memo):raw;}
}
