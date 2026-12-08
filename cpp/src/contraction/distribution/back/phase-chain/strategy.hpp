#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include <cstdlib>
#include <string_view>
namespace carrier::optimization {
struct ChainPhaseRequest {const QuantumCircuit& source;Policy policy;};
using ChainPhaseStrategy=Strategy<Semantic::distribution,Engine::contraction,ChainPhaseRequest,std::shared_ptr<const ChainPhasePlan>>;
class BuildChainPhase final:public ChainPhaseStrategy {public:std::shared_ptr<const ChainPhasePlan> execute(ChainPhaseRequest request) const override{return ChainPhasePlan::compile_impl(request.source,request.policy);}};
class GeneralChainPhase final:public ChainPhaseStrategy {public:std::shared_ptr<const ChainPhasePlan> execute(ChainPhaseRequest) const override{return {};}};
inline bool chain_phase_enabled(const Policy& policy){
    bool inherited=true;
    if(policy.choice("0104")==Policy::Choice::inherit)if(const auto* option=std::getenv("CARRIER_CHAIN_PHASE")){
        if(std::string_view(option)=="0")inherited=false;
        else if(std::string_view(option)!="1")throw std::invalid_argument("CARRIER_CHAIN_PHASE must be 0 or 1");
    }
    return policy.enabled("0104",inherited);
}
inline const ChainPhaseStrategy& chain_phase(const Policy& policy){
    static const BuildChainPhase chain;static const GeneralChainPhase general;
    return chain_phase_enabled(policy)?static_cast<const ChainPhaseStrategy&>(chain):general;
}
}
