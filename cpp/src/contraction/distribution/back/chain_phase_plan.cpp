#include "contraction/distribution/back/phase-chain/strategy.hpp"
namespace carrier {
bool ChainPhasePlan::enabled(optimization::Policy policy){return optimization::chain_phase_enabled(policy);}
std::shared_ptr<const ChainPhasePlan> ChainPhasePlan::compile(const QuantumCircuit& source,optimization::Policy policy){return optimization::chain_phase(policy).execute({source,policy});}
}
