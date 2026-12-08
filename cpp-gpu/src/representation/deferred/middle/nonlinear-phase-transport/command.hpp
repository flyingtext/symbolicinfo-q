#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {
struct NonlinearPhaseRequest {const PhasePolynomial& source;const Gate& gate;const std::vector<std::size_t>& inverse;const Integer& target_mask;};
using NonlinearPhaseCommand=Strategy<Semantic::deferred,Engine::representation,NonlinearPhaseRequest,std::optional<PhasePolynomial>>;
class TransportNonlinearPhase final : public NonlinearPhaseCommand {
public: std::optional<PhasePolynomial> execute(NonlinearPhaseRequest) const override;
};
class RetainNonlinearPhase final : public NonlinearPhaseCommand {
public: std::optional<PhasePolynomial> execute(NonlinearPhaseRequest) const override {return {};}
};
inline const NonlinearPhaseCommand& nonlinear_phase(const Policy& policy) {
 static const TransportNonlinearPhase transport;static const RetainNonlinearPhase retain;
 return policy.enabled("0035")?static_cast<const NonlinearPhaseCommand&>(transport):retain;
}
}
