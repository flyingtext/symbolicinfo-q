#pragma once
#include "carrier/common/numeric/storage_size.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/execution/execution_cost_profile.hpp"
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
namespace carrier::detail {
// Common arithmetic/storage units, independent of each rule's progress measure.
// Conservative estimates only select among equivalence-checked candidates.
inline std::pair<Integer,Integer> structural_execution_estimate(const CarrierSlice& slice) {
    Integer work=0,storage=0;
    const auto factor=[&](const Factor& f) {
        const Integer entries=f.entries.size();
        work+=entries*std::max(std::size_t(1),f.variables.size());
        storage+=sizeof(Factor)+variable_storage(f.variables)+entry_storage(f.entries);
    };
    const auto operations=[&](const std::vector<QuantumOperation>& ops) {
        for(const auto& op:ops) {
            if(const auto* g=std::get_if<Gate>(&op)) {
                work+=Integer(g->matrix().size())*2;storage+=g->matrix().size()*sizeof(Number);
            } else if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
                work+=Integer(p->angles.size()+p->exact_angles.size())*8;
                storage+=Integer(p->angles.size()+p->exact_angles.size())*(sizeof(Real)+sizeof(Integer));
            } else {work+=16;storage+=sizeof(QuantumOperation);}
        }
    };
    std::visit([&](const auto& p) {
        using T=std::decay_t<decltype(p)>;
        if constexpr(std::is_same_v<T,BoundaryPhaseSlicePayload>) {
            work+=p.unary.size()+2*p.binary.size();storage+=(p.unary.size()+p.binary.size())*sizeof(Number);
        } else if constexpr(std::is_same_v<T,OperationSlicePayload>)operations(p.operations);
        else if constexpr(std::is_same_v<T,PhaseSlicePayload>) {
            work+=(p.phase.angles.size()+p.phase.exact_angles.size())*8;
            storage+=(p.phase.angles.size()+p.phase.exact_angles.size())*(sizeof(Real)+sizeof(Integer));
        } else if constexpr(std::is_same_v<T,Factor>)factor(p);
        else if constexpr(std::is_same_v<T,DiagonalSlicePayload>)factor(p.factor);
        else if constexpr(std::is_same_v<T,FactorizedSlicePayload>)for(const auto& f:p.factors)factor(f);
        else if constexpr(std::is_same_v<T,DiagonalMixerSlicePayload>) {
            work+=Integer(p.input.size())*8;
            for(const auto& layer:p.layers)work+=Integer(layer.output.size())*8;
            work+=p.phase_work;storage+=work*sizeof(Complex);
        } else for(const auto& node:p->nodes()) {
            const auto cost=structural_execution_estimate(node.slice);work+=cost.first;storage+=cost.second;
        }
    },slice.payload());
    operations(slice.residual());
    // Include the fixed conversion/binding overhead per representation boundary.
    work+=slice.boundary().inputs.size()+slice.boundary().outputs.size();
    return {std::move(work),std::move(storage)};
}
inline std::pair<Integer,Integer> execution_estimate(const CarrierSlice& slice) {
    auto result=structural_execution_estimate(slice);
    static const auto profile=ExecutionCostProfile::read(std::getenv("CARRIER_COST_PROFILE"),"cpp-gpu",std::numeric_limits<Real>::digits);
    result.first=profile.score(result.first,result.second,is_gpu_backend(ComputeExecutor::selected(slice.context().policy)));return result;
}
}
