#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
struct PhasePromotionRequest {unsigned existing_axes,requested_axes;};
using PhasePromotionStrategy=Strategy<Semantic::deferred,Engine::contraction,PhasePromotionRequest,bool>;
class ReusePartialPhase final:public PhasePromotionStrategy {public:bool execute(PhasePromotionRequest) const override{return true;}};
class RebuildPartialPhase final:public PhasePromotionStrategy {public:bool execute(PhasePromotionRequest r) const override{return r.existing_axes<=r.requested_axes;}};
inline const PhasePromotionStrategy& phase_promotion(const Policy& p){static const ReusePartialPhase reuse;static const RebuildPartialPhase rebuild;return p.enabled("0114")?static_cast<const PhasePromotionStrategy&>(reuse):rebuild;}
}
