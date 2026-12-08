#include "contraction/distribution/back/phase-mass/strategy.hpp"
namespace carrier {
std::shared_ptr<const PhaseMassPlan> PhaseMassPlan::compile(const QuantumCircuit& circuit,const std::vector<Predicate>& conditions,optimization::Policy policy){return optimization::phase_mass(policy).execute({circuit,conditions,policy});}
}
