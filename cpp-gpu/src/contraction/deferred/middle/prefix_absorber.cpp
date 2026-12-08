#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "representation/deferred/middle/compressed-state-evolution/strategy.hpp"
#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <set>
namespace carrier {
QuantumCircuit PrefixAbsorber::absorb(const QuantumCircuit& input_source,std::size_t max_wires,
    std::size_t max_operations,std::size_t max_nodes,Report* report,optimization::Policy policy) {
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
    const optimization::NumberProduct product(policy);
    const optimization::NumericBitOperations bits(policy);
    if(report) *report={};
    if(max_wires==0 || max_operations==0 || max_nodes==0) return source;
    // A local dense trial is only a bounded compiler workspace, never the full
    // large register. Exact compressed output is admitted only if its cost falls.
    if(max_wires>12) max_wires=12;
    std::set<Integer> active;
    if(source.initial_state()) {
        if(source.qubits()>Integer(max_wires)) return source;
        for(Integer q=0;q<source.qubits();++q) active.insert(q);
    }
    std::size_t prefix=0;bool entangling=false;Integer local_work=1;
    for(const auto& operation:source.operations()) {
        if(prefix==max_operations || std::holds_alternative<QuantumFilter>(operation) || std::holds_alternative<ControlledGate>(operation)) break;
        auto candidate=active;
        if(const auto* gate=std::get_if<Gate>(&operation)) {
            candidate.insert(gate->targets().begin(),gate->targets().end());
        } else {
            auto include=[&](const auto& terms) {
                for(const auto& [mask,value]:terms) {
                    (void)value;Integer remaining=mask;
                    while(remaining!=0) {candidate.insert(Integer(boost::multiprecision::lsb(remaining)));remaining&=remaining-1;}
                }
            };
            if(const auto* phase=std::get_if<PhasePolynomial>(&operation)) {include(phase->angles);include(phase->exact_angles);}
            else include(std::get<WalshDiagonal>(operation).coefficients);
        }
        if(candidate.size()>max_wires) break;
        Integer cost=1;
        if(const auto* gate=std::get_if<Gate>(&operation)) cost=Integer(1)<<gate->targets().size();
        else if(const auto* phase=std::get_if<PhasePolynomial>(&operation)) cost=2*Integer(phase->angles.size()+phase->exact_angles.size());
        else cost=2*Integer(std::get<WalshDiagonal>(operation).coefficients.size());
        if(cost<local_work) cost=local_work;
        if(Integer(prefix+1)*(Integer(1)<<candidate.size())*cost>262144) break;
        local_work=cost;active=std::move(candidate);++prefix;
        if(const auto* gate=std::get_if<Gate>(&operation)) entangling|=gate->targets().size()>1;
    }
    if(prefix==0 || active.empty() || !entangling) return source;
    const std::vector<Integer> wires(active.begin(),active.end());
    const auto dimension=std::size_t(1)<<wires.size();
    std::vector<Number> state(dimension);
    if(source.initial_state()) for(std::size_t key=0;key<dimension;++key) state[key]=source.initial_state()->amplitude(Integer(key),policy);
    else {
        std::size_t key=0;
        for(std::size_t i=0;i<wires.size();++i) if(bits.test(source.basis(),detail::index(wires[i]))) key|=std::size_t(1)<<i;
        state[key]=1;
    }
    auto global_key=[&](std::size_t key) {
        Integer global=source.basis();
        for(std::size_t i=0;i<wires.size();++i) {
            bits.unset(global,detail::index(wires[i]));
            if((key>>i)&1) bits.set(global,detail::index(wires[i]));
        }
        return global;
    };
    const Integer initial_cost=source.initial_state()?source.initial_state()->stored_entries():Integer(2*detail::index(source.qubits()));
    Integer removed_cost=0,best_gain=0;std::size_t chosen=0;
    std::optional<TensorTrain> best;
    for(std::size_t index=0;index<prefix;++index) {
        const auto& operation=source.operations()[index];
        if(const auto* gate=std::get_if<Gate>(&operation)) {
            std::vector<std::size_t> positions;std::size_t mask=0;
            for(const auto& q:gate->targets()) {auto i=std::lower_bound(wires.begin(),wires.end(),q)-wires.begin();positions.push_back(i);mask|=std::size_t(1)<<i;}
            std::vector<Number> next(dimension);const auto local_dim=std::size_t(1)<<positions.size();
            for(std::size_t in=0;in<dimension;++in) if(!state[in].is_zero()) {
                std::size_t column=0;
                for(std::size_t i=0;i<positions.size();++i) column|=((in>>positions[i])&1)<<i;
                for(std::size_t row=0;row<local_dim;++row) {
                    auto out=in&~mask;
                    for(std::size_t i=0;i<positions.size();++i) out|=((row>>i)&1)<<positions[i];
                    next[out]=next[out]+product(gate->matrix()[row*local_dim+column],state[in]);
                }
            }
            for(const auto& value:gate->matrix()) removed_cost+=!value.is_zero();
            state=std::move(next);
        } else if(const auto* phase=std::get_if<PhasePolynomial>(&operation)) {
            const auto terms=phase->trigonometric_terms(policy);removed_cost+=terms.size()*2;
            for(std::size_t key=0;key<dimension;++key) for(const auto& [mask,value]:terms) {
                auto factor=value;if(tensor_detail::parity(Integer(global_key(key)&mask))) factor.imag=-factor.imag;
                state[key]=product(state[key],Number(factor));
            }
        } else {
            const auto& terms=std::get<WalshDiagonal>(operation).coefficients;removed_cost+=terms.size()*2;
            for(std::size_t key=0;key<dimension;++key) {
                Number value;
                for(const auto& [mask,c]:terms) value=value+(tensor_detail::parity(Integer(global_key(key)&mask))?-c:c);
                state[key]=product(state[key],value);
            }
        }
        if(index+1!=prefix && index+1!=8 && index+1!=16) continue;
        if(report) ++report->candidates;
        Factor table{wires,{}};
        for(std::size_t key=0;key<dimension;++key) if(!state[key].is_zero()) table.entries.emplace(Integer(key),state[key]);
        try {
            const auto dd=DecisionDiagram::from_sparse(table,65536,policy);
            if(dd.nodes()>max_nodes) continue;
            const auto local=TensorTrain::from_diagram(dd);
            std::vector<TensorTrain::Core> cores;std::size_t next=0;Integer bond=1;
            for(std::size_t q=0;q<detail::index(source.qubits());++q) {
                if(next<wires.size() && wires[next]==Integer(q)) {
                    cores.push_back(local.cores()[next++]);bond=TensorTrain::right(cores.back());
                } else {
                    TensorTrain::GatherCore core{bond,bond,{},{}};
                    for(Integer l=0;l<bond;++l) for(bool bit:{false,true}) {
                        core.next.push_back(l);core.weights.emplace_back(bit==bits.test(source.basis(),q)?1:0);
                    }
                    cores.emplace_back(std::move(core));
                }
            }
            TensorTrain candidate(std::move(cores));const Integer gain=initial_cost+removed_cost-candidate.stored_entries();
            if(gain>best_gain) {best_gain=gain;chosen=index+1;best=std::move(candidate);}
        } catch(const ConversionLimit&) {}
    }
    if(!best) return source;
    auto result=source;
    result.initial_=std::make_shared<const TensorTrain>(std::move(*best));result.basis_=0;result.compiled_=false;
    result.operations_.erase(result.operations_.begin(),result.operations_.begin()+chosen);
    if(report) {report->absorbed=chosen;report->state_entries=result.initial_->stored_entries();}
    return result;
}
}

namespace carrier {
QuantumCircuit PrefixAbsorber::absorb_compressed(const QuantumCircuit& source,std::size_t max_operations,std::size_t max_nodes,std::size_t budget,Report* report,optimization::Policy policy) {
 return optimization::compressed_evolution(policy).execute({source,max_operations,max_nodes,budget,report});
}
}
