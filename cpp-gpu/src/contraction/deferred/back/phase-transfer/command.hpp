#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
struct PhaseTransferRequest {std::size_t pending,writes;};
using PhaseTransferCommand=Strategy<Semantic::deferred,Engine::contraction,PhaseTransferRequest,bool>;
class BoundedPhaseTransfer final:public PhaseTransferCommand {public:bool execute(PhaseTransferRequest r) const override{return r.pending>=8*1024*1024 || r.writes>=1024;}};
class DeferredPhaseTransfer final:public PhaseTransferCommand {public:bool execute(PhaseTransferRequest) const override{return false;}};
inline const PhaseTransferCommand& phase_transfer(const Policy& p){static const BoundedPhaseTransfer bounded;static const DeferredPhaseTransfer deferred;return p.enabled("0116")?static_cast<const PhaseTransferCommand&>(bounded):deferred;}
}
