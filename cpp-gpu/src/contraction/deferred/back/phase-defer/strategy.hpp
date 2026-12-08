#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
struct PhaseDeferRequest {std::size_t width,size,chunk_bits,tile_bits;bool has_keys;std::size_t key_count;bool streaming,cooperative;};
using PhaseDeferStrategy=Strategy<Semantic::deferred,Engine::contraction,PhaseDeferRequest,unsigned>;
class DeferredPhaseAxes final:public PhaseDeferStrategy {public:unsigned execute(PhaseDeferRequest) const override;};
class CompletePhaseAxes final:public PhaseDeferStrategy {public:unsigned execute(PhaseDeferRequest) const override{return 0;}};
inline const PhaseDeferStrategy& phase_defer(const Policy& p){static const DeferredPhaseAxes deferred;static const CompletePhaseAxes complete;return p.enabled("0113")?static_cast<const PhaseDeferStrategy&>(deferred):complete;}
}
