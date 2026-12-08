#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/distribution/back/conditional_mass_batch.hpp"
namespace carrier::optimization {
struct ConditionalTile {std::span<const Real> input;std::size_t width;bool lazy;Policy policy;};
using ConditionalBounds=std::optional<std::vector<std::array<Real,4>>>;
using ConditionalStrategy=Strategy<Semantic::distribution,Engine::contraction,ConditionalTile,ConditionalBounds>;
class BoundedConditionalMass final : public ConditionalStrategy {
public: ConditionalBounds execute(ConditionalTile) const override;
};
class ExactConditionalFallback final : public ConditionalStrategy {
public: ConditionalBounds execute(ConditionalTile) const override {return {};}
};
inline const ConditionalStrategy& conditional_strategy(const Policy& policy) {
    static const BoundedConditionalMass bounded;static const ExactConditionalFallback exact;
    return policy.enabled("0086")?static_cast<const ConditionalStrategy&>(bounded):exact;
}
}
