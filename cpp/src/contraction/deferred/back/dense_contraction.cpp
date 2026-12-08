#include "carrier/common/execution/run_telemetry.hpp"
#include "contraction/deferred/back/high-precision-unboxing/strategy.hpp"
namespace carrier {
std::optional<AdaptiveFactor> DenseContraction::apply(const std::vector<AdaptiveFactor>& inputs,const Integer& eliminated,const RepresentationPolicy& policy,std::size_t max_axes,Stats* stats) {
    auto result=optimization::dense_arithmetic(policy.optimizations).execute({inputs,eliminated,policy,max_axes,stats});
    if(result) return RunTelemetry::factor_result(std::move(*result));
    return {};
}
}
