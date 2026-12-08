#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
namespace carrier::optimization {
struct TileFusionRequest {bool quadratic;unsigned tile_bits,remaining_axes;};
using TileFusionStrategy=Strategy<Semantic::deferred,Engine::contraction,TileFusionRequest,unsigned>;
class FusePhaseTile final:public TileFusionStrategy {public:unsigned execute(TileFusionRequest r) const override{return r.quadratic?std::min(r.tile_bits,r.remaining_axes):0;}};
class SeparatePhaseTile final:public TileFusionStrategy {public:unsigned execute(TileFusionRequest) const override{return 0;}};
inline const TileFusionStrategy& phase_tile_fusion(const Policy& p){static const FusePhaseTile fused;static const SeparatePhaseTile separate;return p.enabled("0111")?static_cast<const TileFusionStrategy&>(fused):separate;}
}
