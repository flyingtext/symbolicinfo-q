#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
struct PhaseTableRequest {std::size_t width,tile_bits;};
using PhaseTableStrategy=Strategy<Semantic::deferred,Engine::contraction,PhaseTableRequest,bool>;
class SplitPhaseTables final:public PhaseTableStrategy {public:bool execute(PhaseTableRequest r) const override{return r.width>=r.tile_bits+4;}};
class DirectPhaseFields final:public PhaseTableStrategy {public:bool execute(PhaseTableRequest) const override{return false;}};
inline const PhaseTableStrategy& phase_tables(const Policy& p,bool inherited=true){static const SplitPhaseTables tables;static const DirectPhaseFields direct;return p.enabled("0110",inherited)?static_cast<const PhaseTableStrategy&>(tables):direct;}
}
