#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {
struct RepresentationRequest {const AdaptiveFactor& source;const RepresentationPolicy& policy;};
using RepresentationStrategy=Strategy<Semantic::deferred,Engine::representation,RepresentationRequest,AdaptiveFactor>;
class CostedRepresentation final : public RepresentationStrategy {
public:
    AdaptiveFactor execute(RepresentationRequest request) const override;
};
class OriginalRepresentation final : public RepresentationStrategy {
public:
    AdaptiveFactor execute(RepresentationRequest request) const override {return request.source.with_optimizations(request.policy.optimizations);}
};
inline AdaptiveFactor choose_representation(RepresentationRequest request) {
    if(request.policy.optimizations.enabled("0140"))return CostedRepresentation{}.execute(request);
    return OriginalRepresentation{}.execute(request);
}
}
