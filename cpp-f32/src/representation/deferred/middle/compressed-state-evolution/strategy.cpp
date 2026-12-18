#include "representation/deferred/middle/compressed-state-evolution/strategy.hpp"
#include <set>
#include "representation/deferred/back/compressed-state-evolution/kernel.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
namespace carrier {
QuantumCircuit PrefixAbsorber::absorb_compressed_impl(const QuantumCircuit& input_source,std::size_t max_operations,
    std::size_t max_nodes,std::size_t budget,Report* report,optimization::Policy policy) {
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
    if(report) *report={};
    if(max_operations==0 || max_nodes==0 || budget==0) return source;
    auto result=source;Integer removed=0,best_gain=0;bool entangled=false;
    const Integer initial_cost=source.initial_state()?source.initial_state()->stored_entries():2*source.qubits();
    try {
        auto state=DecisionDiagram::from_train(source.initial_state()?*source.initial_state():TensorTrain::basis(source.qubits(),source.basis(),policy),budget,policy);
        const auto end=std::min(max_operations,source.operations().size());
        for(std::size_t i=0;i<end;++i) {
            const auto& op=source.operations()[i];
            if(std::holds_alternative<QuantumFilter>(op)) break;
            if(const auto* gate=std::get_if<Gate>(&op)) {
                std::vector<Gate> batch{*gate};
                if(policy.enabled("0181") && gate->targets().size()==1) {
                    std::set<Integer> seen{gate->targets()[0]};
                    for(std::size_t j=i+1;j<end && batch.size()<8;++j) {
                        if(std::binary_search(source.layer_ends().begin(),source.layer_ends().end(),j))break;
                        const auto* next=std::get_if<Gate>(&source.operations()[j]);
                        if(!next || next->targets().size()!=1 || !seen.insert(next->targets()[0]).second)break;
                        batch.push_back(*next);
                    }
                }
                state=batch.size()>1?state.acted_independent(batch,budget):state.acted(*gate,budget);
                i+=batch.size()-1;entangled|=gate->targets().size()>1;
                for(const auto& g:batch)for(const auto& v:g.matrix())removed+=!v.is_zero();
            } else if(const auto* controlled=std::get_if<ControlledGate>(&op)) {
                if(controlled->kernel().targets().size()>1) break;
                const auto& g=controlled->kernel();
                if(!g.diagonal()) state=optimization::act_controlled(state,*controlled,budget);
                else {
                    Integer mask=0,pattern=0;
                    for(std::size_t j=0;j<controlled->controls().size();++j) {
                        const auto bit=detail::bit(controlled->controls()[j]);mask|=bit;
                        if(((controlled->pattern()>>j)&1)!=0)pattern|=bit;
                    }
                    if(g.targets().empty()) state=state.modulated(mask,pattern,g.matrix()[0],budget);
                    else {
                        const auto bit=detail::bit(g.targets()[0]);
                        state=state.modulated(mask|bit,pattern,g.matrix()[0],budget);
                        state=state.modulated(mask|bit,pattern|bit,g.matrix()[3],budget);
                    }
                }
                removed+=controlled->controls().size()+g.matrix().size();
                entangled|=!controlled->controls().empty();
            } else if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
                for(const auto& [mask,z]:phase->trigonometric_terms(policy)) {
                    std::map<Integer,Number> values;
                    if(mask==0) values.emplace(0,Number(z));else {values.emplace(0,Number(z.real));values.emplace(mask,Number(Complex{0,z.imag}));}
                    state=state.multiplied(DecisionDiagram::from_walsh(WalshSpectrum(state.variables(),std::move(values),policy),budget,policy),budget);
                    removed+=2;
                }
            } else {
                const auto& values=std::get<WalshDiagonal>(op).coefficients;
                state=state.multiplied(DecisionDiagram::from_walsh(WalshSpectrum(state.variables(),values,policy),budget,policy),budget);removed+=2*Integer(values.size());
            }
            if(state.nodes()>max_nodes) break;
            if(!entangled || (i+1!=end && (i+1)%8!=0)) continue;
            if(i+1!=end && state.nodes()>2048) continue;
            if(report) ++report->candidates;
            auto train=TensorTrain::from_diagram(state);
            // A complete ket avoids building both copies of every gate in
            // the Born graph and their intermediate wire assignments.
            const Integer gain=initial_cost+removed*(i+1==source.operations().size()?4:1)-train.stored_entries();
            if(gain>best_gain) {
                best_gain=gain;result.initial_=std::make_shared<const TensorTrain>(std::move(train));result.basis_=0;result.compiled_=false;
                result.operations_.assign(source.operations().begin()+i+1,source.operations().end());
                if(report) {report->absorbed=i+1;report->state_entries=result.initial_->stored_entries();}
            }
        }
    } catch(const ConversionLimit&) {} // Keep the best completed checkpoint, never a partial gate.
    return result;
}
}
namespace carrier::optimization {
QuantumCircuit AbsorbCompressedPrefix::execute(CompressedEvolutionRequest r) const {return PrefixAbsorber::absorb_compressed_impl(r.source,r.max_operations,r.max_nodes,r.budget,r.report,r.policy);}
}
