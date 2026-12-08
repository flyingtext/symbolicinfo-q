#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
struct PhaseSpecializationRequest {bool streaming;std::size_t width,chunks,steps;bool inherited;const Policy& policy;};
using PhaseSpecializationStrategy=Strategy<Semantic::deferred,Engine::contraction,PhaseSpecializationRequest,bool>;
class SpecializePhase final:public PhaseSpecializationStrategy {public:bool execute(PhaseSpecializationRequest r) const override{return r.streaming && r.width>=20 && r.chunks<=4 && r.steps<=64 && r.policy.enabled("0131",r.inherited);}};
class GenericPhase final:public PhaseSpecializationStrategy {public:bool execute(PhaseSpecializationRequest) const override{return false;}};
inline const PhaseSpecializationStrategy& phase_specialization(const Policy& p){static const SpecializePhase specialized;static const GenericPhase generic;return p.enabled("0131")?static_cast<const PhaseSpecializationStrategy&>(specialized):generic;}
}
