#include "carrier/common/execution/progress.hpp"
#include "carrier/contraction/deferred/middle/lifting/gauss_phase.hpp"
#include "representation/deferred/middle/tensor-train-initial-state/strategy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "contraction/individual/middle/lifting/pinned-ket/strategy.hpp"

namespace carrier {
AmplitudePlan::AmplitudePlan(const QuantumCircuit& circuit,optimization::Policy policy)
    : query_policy_(policy),gauss_(GaussPhasePlan::compile(circuit,policy,GaussPhasePlan::Use::amplitude)),source_(gauss_?circuit:ProgressScope::run("cpu.amplitude.compile",[&]{return circuit.compile(policy);})),slice_execution_(gauss_?nullptr:ProgressScope::run("cpu.amplitude.execution_plan",[&]{return compile_slice_execution(source_,0,policy);})),product_(gauss_ || slice_execution_?std::nullopt:ProgressScope::run("cpu.amplitude.product_state",[&]{return ProductStateSum::compile(source_,16,policy);})),
      peeler_(gauss_ || slice_execution_ || product_?std::nullopt:ProgressScope::run("cpu.amplitude.query_peeler",[&]{return std::optional<QueryPeeler>(std::in_place,source_,policy);})),
      suffix_(gauss_ || slice_execution_ || product_?nullptr:std::make_shared<ReverseSuffixCache>(peeler_->prefix(),8,32,16384,policy)),
      layers_(gauss_ || slice_execution_ || (product_ && !source_.input_layer_count())?nullptr:ProgressScope::run("cpu.amplitude.layer_plan",[&]{return std::make_shared<LayerPlan>(FactorGraph::ket_open(source_.layer_source(),policy),LayerPlan::unlimited_scope,true,policy);})),
      graph_(gauss_ || slice_execution_ || product_?FactorGraph::from_factors({},{},policy):FactorGraph::ket_open(suffix_->active()?suffix_->prefix():peeler_->prefix(),policy)),
      frontier_(FactorContraction::prepare_queries(graph_,16,false,policy)) {
        if(!gauss_ && !slice_execution_ && !product_ && source_.qubits()>=20 && policy.enabled("0186"))
            pinned_front_=FactorGraph::ket_front(source_,policy);
        // Topology scores omit cross-key suffix reuse; preserve that specialized cache.
        if(!gauss_ && !slice_execution_ && !product_ && !suffix_->active() && layers_ && LayerPlan::score(layers_->graph(),policy)<LayerPlan::score(graph_,policy)) {
            graph_=layers_->graph();frontier_=FactorContraction::prepare_queries(graph_,16,false,policy);layer_execution_=true;
        }
    }
Number AmplitudePlan::evaluate(const Integer& key) const {
    ProgressScope progress("amplitude.evaluate");
    const optimization::NumberProduct multiply(query_policy_);
    AmplitudeEvaluator::validate(source_,key);
    if(gauss_) return gauss_->amplitude(key);
    if(slice_execution_) return slice_execution_->evaluate(key);
    if(product_) return product_->amplitude(key);
    if(pinned_front_) if(auto candidate=optimization::PinnedKet::prepare(*pinned_front_,key,16,query_policy_)) {
        Number value=1;
        const RepresentationPolicy representation{.optimizations=query_policy_};
        for(const auto& tensor:candidate->plan.execute(candidate->tensors,representation))
            value=multiply(value,tensor.at(0));
        return value;
    }
    if(layer_execution_) {
        const Integer mask=(Integer(1)<<detail::index(source_.qubits()))-1;
        return frontier_.with_observations(graph_.observations({Predicate::subcube(mask,key)})).contracted().result();
    }
    const auto resolved=peeler_->resolve(key);if(resolved.factor.is_zero()) return Number(0);
    const auto& reduced=resolved.key;
    if(suffix_ && suffix_->active()) return multiply(resolved.factor,frontier_.with_observations(suffix_->observations(graph_,reduced)).contracted().result());
    const Integer mask=(Integer(1)<<detail::index(source_.qubits()))-1;
    if(auto value=frontier_.product_mass(graph_.outputs(),mask,reduced)) return multiply(resolved.factor,(*value));
    auto cursor=frontier_.with_observations(graph_.observations({Predicate::subcube(mask,reduced)}));
    cursor=cursor.contracted();
    return multiply(resolved.factor,cursor.result());
}
void AmplitudeEvaluator::validate(const QuantumCircuit& circuit, const Integer& key) {
    if (key<0 || (key>>detail::index(circuit.qubits()))!=0)
        throw std::out_of_range("amplitude key outside quantum register");
}
Integer AmplitudeEvaluator::parse(const QuantumCircuit& circuit, std::string_view bits) {
    if (Integer(bits.size())!=circuit.qubits())
        throw std::invalid_argument("bitstring width must equal the quantum register width");
    Integer key=0;
    for (char bit:bits) {
        if (bit!='0' && bit!='1') throw std::invalid_argument("bitstring must contain only 0 and 1");
        key<<=1;
        if (bit=='1') ++key;
    }
    return key;
}
FactorContraction AmplitudeEvaluator::contraction(const QuantumCircuit& circuit, const Integer& key,
                                                 RepresentationPolicy policy) {
    validate(circuit,key);
    return FactorContraction(FactorGraph::ket(circuit.compile(policy.optimizations),key,policy.optimizations),policy);
}
Number AmplitudeEvaluator::evaluate(const QuantumCircuit& circuit, const Integer& key) {
    validate(circuit,key);
    if(GaussPhasePlan::has_boundaries(circuit.layer_source(),{}))
        return AmplitudePlan(circuit).evaluate(key);
    const auto compiled=circuit.compile();
    if(compiled.initial_state() && compiled.operations().empty()) return compiled.initial_state()->amplitude(key);
    if(auto phase=compile_slice_execution(compiled)) return phase->evaluate(key);
    if(auto product=ProductStateSum::compile(compiled)) return product->amplitude(key);
    return AmplitudePlan(compiled).evaluate(key);
}
std::vector<Number> AmplitudeEvaluator::evaluate_many(const QuantumCircuit& circuit,const std::vector<Integer>& keys,optimization::Policy policy) {
    for (const auto& key:keys) validate(circuit,key);
    std::vector<Number> result(keys.size());
    if(keys.empty()) return result;
    const auto compiled=circuit.compile(policy);
    if(compiled.initial_state() && compiled.operations().empty() && optimization::initial_state(policy).preserves_bonds()) {
        Parallel::for_each(keys.size(),1,[&](std::size_t i){result[i]=compiled.initial_state()->amplitude(keys[i],policy);},policy);
        return result;
    }
    return AmplitudePlan(compiled,policy).evaluate_many(keys);
}
Number AmplitudeEvaluator::evaluate(const QuantumCircuit& circuit, std::string_view bits) {
    return evaluate(circuit,parse(circuit,bits));
}
Number ContractionEngine::amplitude(const QuantumCircuit& source, const Integer& key) const {
    if(optimizations_==optimization::Policy{}) return AmplitudeEvaluator::evaluate(source,key);
    AmplitudeEvaluator::validate(source,key);
    return AmplitudePlan(source,optimizations_).evaluate(key);
}
Number ContractionEngine::amplitude(const QuantumCircuit& source, std::string_view bits) const {
    if(optimizations_==optimization::Policy{}) return AmplitudeEvaluator::evaluate(source,bits);
    const auto key=AmplitudeEvaluator::parse(source,bits);
    return AmplitudePlan(source,optimizations_).evaluate(key);
}
} // namespace carrier
