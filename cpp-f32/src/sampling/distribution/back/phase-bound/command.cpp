#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/contraction/distribution/back/phase_bound_plan.hpp"
namespace carrier {
std::array<Integer,3> PhaseTracePlan::bound_stats() const {
    return {Integer(bound_queries_.load()),Integer(bound_decisions_.load()),Integer(bound_fallbacks_.load())};
}
std::optional<bool> PhaseTracePlan::choose(const Integer& mask,const Integer& pattern,std::size_t bit,
                                          const std::function<Real()>& uniform) const {
    if(bit>=input_.size())throw std::out_of_range("phase bound split outside register");
    if(mask<0 || pattern<0)throw std::invalid_argument("negative phase bound assignment");
    const Integer fixed=mask&register_mask_,flag=Integer(1)<<bit;
    if((pattern&fixed)!=pattern || (fixed&flag)!=0)return {};
    std::call_once(bounds_once_,[&]{bounds_=PhaseBoundPlan::compile(*this);});
    if(!bounds_)return {};
    ++bound_queries_;
    const auto left=bounds_->mass_bounds(fixed|flag,pattern),right=bounds_->mass_bounds(fixed|flag,pattern|flag);
    // Preserve deterministic-path RNG consumption: draw only when both
    // branches have been proved nonzero.
    if(left[0]<=0 || right[0]<=0)return {};
    const auto draw=uniform();
    if(draw<0 || draw>=1)throw std::invalid_argument("uniform value outside [0,1)");
    const auto u=exact_decimal(draw);
    if(u) {
        if(*u*(left[0]+right[1])<left[0]) {++bound_decisions_;return false;}
        if(*u*(left[1]+right[0])>=left[1]) {++bound_decisions_;return true;}
    }
    // The same draw is reused after refinement; the enclosure is never used
    // as an approximate probability when it cannot certify a decision.
    ++bound_fallbacks_;
    const auto masses=split(mask,pattern,bit,true);
    if(masses[0]+masses[1]<=0)throw std::domain_error("empty phase sampling support");
    return draw>=Real(masses[0]/(masses[0]+masses[1]));
}
}
