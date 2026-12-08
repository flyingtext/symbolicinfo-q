#pragma once
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"

namespace carrier {
struct ObservationRequest {
    Predicate event;
    WeightSemantics semantics = WeightSemantics::squared_magnitude;
};
struct Observation {
    Integer index;
    Integer cycles;
    Real phase;
    Real probability;
};

// Resolve timeline observations and create independent conditional samplers.
class SamplingEngine final {
public:
    ConditionalSampler sampler(Distribution distribution, std::optional<Integer> seed = {},
                               std::size_t cache_capacity = 4096) const {
        return ConditionalSampler(std::move(distribution),std::move(seed),cache_capacity);
    }
    SampleResult sample(Distribution distribution, Integer shots, std::optional<Integer> seed = {}) const {
        return sampler(std::move(distribution),std::move(seed)).sample(std::move(shots));
    }
    SamplingEngine observed(const Distribution& distribution, const ObservationRequest& request,
                            const Integer& cycles, const Real& phase) const;
    const std::vector<Observation>& observations() const noexcept { return observations_; }
private:
    std::vector<Observation> observations_;
};
} // namespace carrier
