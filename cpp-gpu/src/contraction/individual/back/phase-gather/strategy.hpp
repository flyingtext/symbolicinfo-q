#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
using PhaseGatherStrategy=Strategy<Semantic::individual,Engine::contraction,bool,bool>;
class DevicePhaseGather final:public PhaseGatherStrategy {public:bool execute(bool available) const override{return available;}};
class HostPhaseGather final:public PhaseGatherStrategy {public:bool execute(bool) const override{return false;}};
inline const PhaseGatherStrategy& phase_gather(const Policy& p,bool inherited){static const DevicePhaseGather device;static const HostPhaseGather host;return p.enabled("0122",inherited)?static_cast<const PhaseGatherStrategy&>(device):host;}
}
