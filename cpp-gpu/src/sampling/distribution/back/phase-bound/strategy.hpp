#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/distribution/back/phase_bound_plan.hpp"
namespace carrier::optimization {
using PhaseBoundStrategy=Strategy<Semantic::distribution,Engine::sampling,const PhaseTracePlan&,std::shared_ptr<const PhaseBoundPlan>>;
class CertifiedPhaseBound final:public PhaseBoundStrategy {public:std::shared_ptr<const PhaseBoundPlan> execute(const PhaseTracePlan& source) const override{return PhaseBoundPlan::compile_impl(source);}};
class ExactPhaseSampling final:public PhaseBoundStrategy {public:std::shared_ptr<const PhaseBoundPlan> execute(const PhaseTracePlan&) const override{return {};}};
inline const PhaseBoundStrategy& phase_bounds(const Policy& policy,bool inherited){static const CertifiedPhaseBound bounds;static const ExactPhaseSampling exact;return policy.enabled("0106",inherited)?static_cast<const PhaseBoundStrategy&>(bounds):exact;}
}
