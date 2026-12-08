#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/front/session_operation.hpp"
namespace carrier::optimization {
struct SessionAppendRequest {QuantumCircuit& circuit;const std::vector<SessionOperation>& operations;std::size_t first;};
using SessionAppendStrategy=Strategy<Semantic::dynamics,Engine::dynamics,SessionAppendRequest,std::size_t>;
class AppendSessionBatch final:public SessionAppendStrategy {public:std::size_t execute(SessionAppendRequest) const override;};
class AppendOneOperation final:public SessionAppendStrategy {public:std::size_t execute(SessionAppendRequest) const override {return 0;}};
inline const SessionAppendStrategy& session_append(const Policy& p){static const AppendSessionBatch batch;static const AppendOneOperation one;return p.enabled("0042")?static_cast<const SessionAppendStrategy&>(batch):one;}
}
