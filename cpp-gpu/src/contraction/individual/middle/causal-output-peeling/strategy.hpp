#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/individual/middle/query_peeler.hpp"
namespace carrier::optimization {
struct PeelingRequest {QueryPeeler& plan;const QuantumCircuit& source;};
using PeelingStrategy=Strategy<Semantic::individual,Engine::contraction,PeelingRequest,void>;
class PrepareOutputFrontier final : public PeelingStrategy {
public: void execute(PeelingRequest) const override;
};
class KeepOutputCircuit final : public PeelingStrategy {
public: void execute(PeelingRequest) const override {}
};
inline const PeelingStrategy& output_peeling(const Policy& policy) {
 static const PrepareOutputFrontier prepared;static const KeepOutputCircuit original;
 return policy.enabled("0034")?static_cast<const PeelingStrategy&>(prepared):original;
}
}
