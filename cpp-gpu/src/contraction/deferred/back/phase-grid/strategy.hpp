#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <bit>
#include <cstddef>
namespace carrier::optimization {
struct PhaseGridRequest {std::size_t groups,limit;};
using PhaseGridStrategy=Strategy<Semantic::deferred,Engine::contraction,PhaseGridRequest,std::size_t>;
class PowerOfTwoPhaseRows final:public PhaseGridStrategy {public:std::size_t execute(PhaseGridRequest r) const override{return r.groups<=r.limit?r.groups:std::bit_floor(r.limit);}};
class DeviceLimitPhaseRows final:public PhaseGridStrategy {public:std::size_t execute(PhaseGridRequest r) const override{return std::min(r.groups,r.limit);}};
inline const PhaseGridStrategy& phase_grid(const Policy& p){static const PowerOfTwoPhaseRows compact;static const DeviceLimitPhaseRows ordinary;return p.enabled("0132")?static_cast<const PhaseGridStrategy&>(compact):ordinary;}
}
