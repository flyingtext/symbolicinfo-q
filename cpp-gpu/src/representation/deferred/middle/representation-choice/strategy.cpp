#include "carrier/common/execution/run_telemetry.hpp"
#include <bit>
#include "representation/deferred/middle/representation-storage-tiebreak/strategy.hpp"
#include "representation/deferred/middle/representation-choice/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
AdaptiveFactor CostedRepresentation::execute(RepresentationRequest request) const {
    const auto& policy=request.policy;
    auto best=request.source.with_optimizations(policy.optimizations);
    // A strict decrease in stored units prevents representation oscillation.
    // Trial budgets bound optional conversions; failure preserves the source.
    for(;;) {
        auto source=best;
        if(source.units()<policy.minimum_entries || policy.trial_work==0) return best;
        bool improved=false;
        auto metrics=[&](const AdaptiveFactor& factor) {
            RepresentationSize size{factor.units(),factor.backend()};
            if(policy.optimizations.enabled("0048")) {
                size.bytes=factor.storage_bytes();
                Integer work=0;
                const auto units=factor.units(),width=factor.variables().size();
                if(policy.next_operation==RepresentationPolicy::NextOperation::point) {
                    if(factor.backend()==TensorBackend::sparse)work=std::bit_width(units);
                    else if(factor.backend()==TensorBackend::walsh)work=Integer(units)*std::max(std::size_t(1),(width+63)/64);
                    else work=std::min(width,units);
                } else if(policy.next_operation==RepresentationPolicy::NextOperation::sum) {
                    work=units;
                    if(factor.backend()==TensorBackend::sparse)work*=1+std::bit_width(units);
                }
                size.next_work=std::move(work);
            }
            return size;
        };
        auto best_size=metrics(best);
        auto accept=[&](AdaptiveFactor candidate) {
            auto size=metrics(candidate);
            if(prefer_representation({size,best_size},policy.optimizations)){
                best=std::move(candidate);best_size=std::move(size);improved=true;
            }
        };
        std::optional<AdaptiveFactor> candidates[3];
        Parallel::for_each(3,source.units()>=64?1:3,[&](std::size_t choice) {
            try {
                if (choice==0 && policy.walsh && source.backend()!=TensorBackend::walsh) {
                    if (const auto* f=std::get_if<Factor>(source.value_.get())) candidates[choice]=AdaptiveFactor(WalshSpectrum::from_sparse(*f,policy.trial_work,policy.optimizations),policy.optimizations);
                    else candidates[choice]=AdaptiveFactor(std::get<DecisionDiagram>(*source.value_).with_optimizations(policy.optimizations).walsh(policy.trial_work),policy.optimizations);
                } else if (choice==1 && policy.dd && source.backend()!=TensorBackend::dd) {
                    if (const auto* f=std::get_if<Factor>(source.value_.get())) candidates[choice]=AdaptiveFactor(DecisionDiagram::from_sparse(*f,policy.trial_work,policy.optimizations));
                    else candidates[choice]=AdaptiveFactor(DecisionDiagram::from_walsh(std::get<WalshSpectrum>(*source.value_),policy.trial_work,policy.optimizations));
                } else if (choice==2 && source.backend()!=TensorBackend::sparse) {
                    if (const auto* w=std::get_if<WalshSpectrum>(source.value_.get())) candidates[choice]=AdaptiveFactor(w->sparse(policy.trial_work,policy.optimizations),policy.optimizations);
                    else candidates[choice]=AdaptiveFactor(std::get<DecisionDiagram>(*source.value_).sparse(policy.trial_work,policy.optimizations),policy.optimizations);
                }
            } catch (const ConversionLimit&) {}
        },policy.optimizations);
        for (auto& candidate:candidates) if (candidate) accept(std::move(*candidate));
        if(!improved) return best;
        // Count the adopted round winner after evaluating all competing backends.
        if(best.backend()==TensorBackend::walsh && best_size.units<source.units())
            RunTelemetry::increment(RunTelemetry::Counter::walsh_strictly_smaller_adopted);
    }
}
}
