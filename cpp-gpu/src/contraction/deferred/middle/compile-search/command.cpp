#include "contraction/deferred/middle/compile-search/command.hpp"
#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
#include "carrier/representation/deferred/front/diagonal_product_mixer.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
QuantumCircuit CircuitCompiler::search_impl(const QuantumCircuit& input_source,std::size_t rounds,
    std::size_t max_operations,std::size_t max_wires,std::size_t max_nodes,SearchReport* report,optimization::Policy policy) {
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
    if(report) *report={};
    auto score=[](const QuantumCircuit& circuit) {
        Integer work=circuit.initial_state()?circuit.initial_state()->stored_entries():2*circuit.qubits();
        for(const auto& op:circuit.operations()) {
            if(const auto* gate=std::get_if<Gate>(&op)) {for(const auto& value:gate->matrix()) work+=!value.is_zero();}
            else if(const auto* phase=std::get_if<PhasePolynomial>(&op)) work+=2*Integer(phase->angles.size()+phase->exact_angles.size());
            else if(const auto* walsh=std::get_if<WalshDiagonal>(&op)) work+=2*Integer(walsh->coefficients.size());
            else ++work;
        }
        return std::make_pair(work,circuit.operations().size());
    };
    auto raw=source,best=local(source,true,0,policy);
    // Preserve product/phase/local boundaries used by dense phase evaluation
    // and observation-specific partial traces. Absorbing the input would hide
    // these unitary cancellations behind an initial-state tensor train.
    const bool structured=circuit::registered_execution_region(best,policy) || (best.qubits()>16 && bool(PhaseTracePlan::compile(best)));
    for(std::size_t round=0;round<rounds && !structured && !raw.operations().empty();++round) {
        if(report) ++report->rounds;
        auto selected_raw=raw;auto selected=best;Integer absorbed=0;
        // Preserve the winning unfused suffix for the next round. Local fusion
        // must not destroy future candidate absorption boundaries.
        struct Trial {std::optional<QuantumCircuit> raw,compiled;PrefixAbsorber::Report report;};
        std::array<Trial,3> trials;
        const std::array<std::size_t,3> depths{0,4,16};
        Parallel::for_each(trials.size(),raw.operations().size()>=32?1:4,[&](std::size_t index) {
            const auto depth=depths[index];
            const auto candidate_source=depth?local(raw,true,depth,policy):raw;
            PrefixAbsorber::Report trial;
            auto candidate_raw=PrefixAbsorber::absorb(candidate_source,max_wires,max_operations,max_nodes,&trial,policy);
            if(trial.absorbed==0 && depth==0) {
                bool structured=true;std::size_t count=0;
                for(const auto& op:candidate_source.operations()) {
                    if(count++==max_operations) break;
                    if(const auto* gate=std::get_if<Gate>(&op)) {
                        if(!gate->symbolic_matrix() && !gate->monomial()) {structured=false;break;}
                    } else {structured=false;break;}
                }
                if(structured) candidate_raw=PrefixAbsorber::absorb_compressed(candidate_source,max_operations,max_nodes,65536,&trial,policy);
            }
            trials[index].report=trial;
            if(trial.absorbed!=0) {trials[index].compiled=local(candidate_raw,true,0,policy);trials[index].raw=std::move(candidate_raw);}
        },policy);
        for(auto& trial:trials) {
            if(report) report->candidates+=trial.report.candidates;
            if(trial.compiled && score(*trial.compiled)<score(selected)) {
                selected=std::move(*trial.compiled);selected_raw=std::move(*trial.raw);absorbed=trial.report.absorbed;
            }
        }
        if(absorbed==0) break;
        best=std::move(selected);raw=std::move(selected_raw);
        if(report) report->absorbed+=absorbed;
    }
    best.slice_slot_=std::make_shared<CircuitSliceSlot>();best.compiled_=true;return best;
}
}
namespace carrier::optimization {
QuantumCircuit SearchCompiledCandidates::execute(CompileSearchRequest r) const {
 return CircuitCompiler::search_impl(r.source,r.rounds,r.max_operations,r.max_wires,r.max_nodes,r.report,r.policy);
}
QuantumCircuit LocalCompilationOnly::execute(CompileSearchRequest r) const {
 return CircuitCompiler::local_only(r.source,r.report,r.policy);
}
}
