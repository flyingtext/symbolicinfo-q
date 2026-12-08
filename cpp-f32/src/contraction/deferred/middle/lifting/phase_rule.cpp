#include "carrier/contraction/deferred/middle/lifting/phase_rule.hpp"
#include "carrier/contraction/deferred/middle/lifting/phase_slice.hpp"
namespace carrier {
circuit::Rewrite lift_phase_rule(const CarrierSlice& source,std::size_t cells) {
    circuit::Rewrite result;
    const auto& phase=std::get<PhaseSlicePayload>(source.payload());
    if((Integer(1)<<phase.support.size())>cells){result.outcome=circuit::Outcome::cell_budget;return result;}
    result.replacement=PhaseSliceLifting::apply(source);
    result.outcome=circuit::Outcome::applied;result.before=1;result.after=0;return result;
}
}
