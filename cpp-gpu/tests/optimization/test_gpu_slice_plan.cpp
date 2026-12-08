#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/back/layer_plan.hpp"
#include "carrier/contraction/individual/back/amplitude_boundary_plan.hpp"
#include "carrier/contraction/individual/middle/query_peeler.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "contraction/deferred/back/device-buffer-budget/strategy.hpp"
#include "../../examples/support/random_ensemble.hpp"
#include <iostream>
using namespace carrier;
static void check(bool value){if(!value)throw std::runtime_error("GPU slice plan regression");}
int main(){try{
    check(optimization::DeviceBufferBudget::scope_limit(ComputeBackend::gpu)==24);
    check(optimization::DeviceBufferBudget::scope_limit(ComputeBackend::cpu)==22);
    auto session=Carrier::quantum(50).session();
    for(const auto& gate:demo::random_ensemble(50,10,42,1))session.gate(gate.name,gate.targets,gate.angles);
    const auto snapshot=session.compile();const auto policy=snapshot.optimizations();
    const auto circuit=snapshot.circuit().compile(policy);QueryPeeler peeler(circuit,policy);
    LayerPlan layers(FactorGraph::ket_open(circuit.layer_source(),policy),LayerPlan::unlimited_scope,true,policy);
    bool layered=false;const auto boundary=AmplitudeBoundaryPlan::prepare(peeler.prefix(),&layers,layered,policy);
    const auto factors=boundary->bind(layered?Integer(0):peeler.resolve(0).key);
    // Automatic permits topology capture without a hardware adapter. A 1 GiB
    // complex workspace models the user's 2 GiB scaled GPU binding bound.
    ComputeExecutor::select(ComputeBackend::automatic);
    ContractionPlan::FloatSession cache(policy);ConditionedComputeGraph graph;
    const auto result=ContractionPlan::floating_sum(factors,24,1073741816ULL,nullptr,&cache,&graph,false);
    check(bool(result) && !graph.inputs.empty() && graph.cut_count<=14);
    check(std::uint64_t(graph.cells)*16<=2147483647ULL);
    Integer work=0;for(const auto& step:graph.steps)work+=Integer(step.size)*2*step.inputs.size();
    work<<=graph.cut_count;
    // Old width-22 plan: 17 cuts and 15,703,209,934,848 term operations.
    check(work>0 && work<Integer("10000000000000"));
    std::cout<<"cuts="<<graph.cut_count<<" assignments="<<(Integer(1)<<graph.cut_count)
             <<" cells="<<graph.cells<<" contraction_work="<<work<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
