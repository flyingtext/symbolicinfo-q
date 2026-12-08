#include "contraction/individual/back/amplitude-query-reuse/proxy.hpp"
#pragma once
#include "carrier/carrier.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <mutex>

namespace carrier::detail {
struct CarrierState {
    mutable optimization::AmplitudeQueryCache<AmplitudePlan> amplitude_cache;
    std::shared_ptr<AmplitudePlan> amplitudes() const {
        return amplitude_cache.get(optimizations,[&]{return std::make_shared<AmplitudePlan>(representation.circuit(),optimizations);});
    }
    // A new session revision has a different circuit, so its query cache starts empty.
    CarrierState(const CarrierState& other)
        : dynamics(other.dynamics),representation(other.representation),contraction(other.contraction),sampling(other.sampling),optimizations(other.optimizations) {}
    DynamicsEngine dynamics;
    RepresentationEngine representation;
    ContractionEngine contraction;
    SamplingEngine sampling;
    optimization::Policy optimizations;
    CarrierState(DynamicsParameters parameters, CarrierMap map, Real phase, Number tag)
        : dynamics(std::move(parameters), std::move(phase), std::move(tag)), representation(map),contraction(map.optimizations()),optimizations(map.optimizations()) {}
};
} // namespace carrier::detail
