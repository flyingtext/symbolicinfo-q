#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier::optimization {
using FourierCxStrategy=Strategy<Semantic::deferred,Engine::representation,const Gate&,bool>;
class FourierCx final : public FourierCxStrategy {
public: bool execute(const Gate& gate) const override {const auto& targets=gate.targets();return targets.size()==2 && gate.matrix()==Gate::cx(targets[0],targets[1]).matrix();}
};
class MatrixCx final : public FourierCxStrategy {public: bool execute(const Gate&) const override{return false;}};
inline const FourierCxStrategy& fourier_cx(const Policy& policy){static const FourierCx optimized;static const MatrixCx reference;return policy.enabled("0081")?static_cast<const FourierCxStrategy&>(optimized):reference;}
}
