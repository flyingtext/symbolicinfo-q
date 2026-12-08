#include "sampling/distribution/back/phase-bound/strategy.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include <cstdlib>
#include <string_view>
namespace carrier {
std::shared_ptr<const PhaseBoundPlan> PhaseBoundPlan::compile(const PhaseTracePlan& source){
    const auto* option=std::getenv("CARRIER_PHASE_BOUNDS");
    return optimization::phase_bounds(source.optimizations_,!option || std::string_view(option)!="0").execute(source);
}
}
