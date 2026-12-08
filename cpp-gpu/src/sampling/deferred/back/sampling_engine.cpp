#include "carrier/sampling/deferred/back/sampling_engine.hpp"

namespace carrier {
SamplingEngine SamplingEngine::observed(const Distribution& distribution, const ObservationRequest& request,
                                        const Integer& cycles, const Real& phase) const {
    auto next = *this;
    next.observations_.push_back({Integer(observations_.size()), cycles, phase, distribution.probability(request.event)});
    return next;
}
} // namespace carrier
