#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
namespace carrier::optimization {
struct DenseRequest {const std::vector<AdaptiveFactor>& inputs;const Integer& eliminated;const RepresentationPolicy& policy;std::size_t max_axes;DenseContraction::Stats* stats;};
using DenseStrategy=Strategy<Semantic::deferred,Engine::contraction,DenseRequest,std::optional<AdaptiveFactor>>;
class CachedUnboxing final : public DenseStrategy {public: std::optional<AdaptiveFactor> execute(DenseRequest) const override;};
class GenericNumbers final : public DenseStrategy {public: std::optional<AdaptiveFactor> execute(DenseRequest) const override;};
inline const DenseStrategy& dense_arithmetic(const Policy& policy) {
    static const CachedUnboxing unboxed;static const GenericNumbers generic;
    return policy.enabled("0056")?static_cast<const DenseStrategy&>(unboxed):generic;
}
}
