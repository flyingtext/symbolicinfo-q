#include "carrier/contraction/deferred/middle/lowering/phase_rule.hpp"
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
namespace carrier {
circuit::Rewrite lower_phase_rule(const CarrierSlice& source,std::size_t) {
    circuit::Rewrite result;
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    if(ops.empty()){result.outcome=circuit::Outcome::empty;return result;}
    const auto lowered=PhaseSliceLowering::apply(ops,Integer(source.boundary().inputs.size()),source.context().policy,nullptr,0,PhaseTrialStage::middle);
    if(!lowered)return result;
    if(lowered->consumed!=ops.size()){result.outcome=circuit::Outcome::partial;return result;}
    const auto& phase=std::get<PhaseSlicePayload>(lowered->slice.payload()).phase;
    PhasePolynomial mapped;
    auto mask=[&](const Integer& m){Integer out=0;for(std::size_t q=0;q<lowered->slice.boundary().inputs.size();++q)if((m&(Integer(1)<<q))!=0)out|=Integer(1)<<detail::index(*lowered->slice.boundary().inputs[q].wire);return out;};
    for(const auto& [m,a]:phase.angles)mapped.angles[mask(m)]=a;
    for(const auto& [m,a]:phase.exact_angles)mapped.exact_angles[mask(m)]=a;
    std::vector<QuantumOperation> residual;
    for(const auto& op:lowered->slice.residual()) {
        const auto& g=std::get<Gate>(op);std::vector<Integer> targets;
        for(const auto& q:g.targets())targets.push_back(*lowered->slice.boundary().inputs[detail::index(q)].wire);
        residual.emplace_back(Gate(std::move(targets),g.matrix(),source.context().policy));
    }
    residual.insert(residual.end(),source.residual().begin(),source.residual().end());
    result.replacement=CarrierSlice::phase(source.boundary(),std::move(mapped),source.context(),source.scale(),std::move(residual),source.origin());
    result.outcome=circuit::Outcome::applied;result.before=2;result.after=1;return result;
}
}
