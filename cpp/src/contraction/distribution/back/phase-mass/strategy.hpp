#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/distribution/back/phase_mass_plan.hpp"
namespace carrier::optimization {
struct PhaseMassRequest {const QuantumCircuit& circuit;const std::vector<Predicate>& conditions;Policy policy;};
using PhaseMassStrategy=Strategy<Semantic::distribution,Engine::contraction,PhaseMassRequest,std::shared_ptr<const PhaseMassPlan>>;
class BuildPhaseMass final:public PhaseMassStrategy {public:std::shared_ptr<const PhaseMassPlan> execute(PhaseMassRequest r) const override{return PhaseMassPlan::compile_impl(r.circuit,r.conditions,r.policy);}};
class GeneralPhaseMass final:public PhaseMassStrategy {public:std::shared_ptr<const PhaseMassPlan> execute(PhaseMassRequest) const override{return {};}};
inline const PhaseMassStrategy& phase_mass(const Policy& p){static const BuildPhaseMass tree;static const GeneralPhaseMass general;return p.enabled("0103")?static_cast<const PhaseMassStrategy&>(tree):general;}
}
