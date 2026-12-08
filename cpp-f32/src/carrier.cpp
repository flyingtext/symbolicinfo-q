#include "carrier/carrier.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier_state.hpp"
#include "carrier/representation/deferred/middle/factor_network.hpp"

namespace carrier {
Carrier::Carrier(DynamicsParameters parameters, CarrierMap representation, Real phase, Number tag)
    : state_(std::make_shared<detail::CarrierState>(std::move(parameters), representation,
                                                  std::move(phase), std::move(tag))) {}
Carrier::Carrier(std::shared_ptr<const detail::CarrierState> state) : state_(std::move(state)) {}
Carrier Carrier::quantum(Integer qubits, Integer basis, DynamicsParameters parameters) {
    auto state = std::make_shared<detail::CarrierState>(std::move(parameters),CarrierMap{Layout::automatic()},Real(0),Number(0));
    state->representation=RepresentationEngine(QuantumCircuit(std::move(qubits),std::move(basis)));
    return Carrier(state);
}
Carrier Carrier::quantum(TensorTrain initial,DynamicsParameters parameters) {
    auto state=std::make_shared<detail::CarrierState>(std::move(parameters),CarrierMap{Layout::automatic()},Real(0),Number(0));
    state->representation=RepresentationEngine(QuantumCircuit(std::move(initial)));return Carrier(state);
}
Carrier Carrier::with_optimizations(optimization::Policy policy) const {
    // Changing policy starts a fresh cache owner; results from another policy
    // cannot mask a disabled algorithm in ON/OFF comparisons.
    auto next=std::make_shared<detail::CarrierState>(*state_);
    next->optimizations=std::move(policy);
    next->dynamics=next->dynamics.with_optimizations(next->optimizations);
    next->contraction=ContractionEngine(next->optimizations);
    if(next->representation.is_quantum())
        next->representation.circuit()=next->representation.circuit().with_matrix_sharing(next->optimizations.enabled("0162"));
    else
        next->representation.map()=next->representation.map().with_optimizations(next->optimizations);
    return Carrier(std::move(next));
}
const optimization::Policy& Carrier::optimizations() const { return state_->optimizations; }
bool Carrier::is_quantum() const { return state_->representation.is_quantum(); }
const RepresentationEngine& Carrier::representation_engine() const { (void)dynamics().design(); return state_->representation; }
const QuantumCircuit& Carrier::circuit() const {
    (void)dynamics().design();
    if (!is_quantum()) throw std::logic_error("carrier has no quantum circuit");
    return state_->representation.circuit();
}
const DynamicsEngine& Carrier::dynamics() const { return state_->dynamics; }
const CarrierMap& Carrier::representation() const {
    (void)dynamics().design();
    if (is_quantum()) throw std::logic_error("quantum carrier uses circuit() representation");
    return state_->representation.map();
}
const ContractionEngine& Carrier::contraction() const { return state_->contraction; }
const SamplingEngine& Carrier::sampling() const { return state_->sampling; }
bool Carrier::deleted() const { return dynamics().deleted(); }
std::vector<Number> Carrier::amplitudes(const std::vector<Integer>& keys) const {
    (void)circuit();return state_->amplitudes()->evaluate_many(keys);
}
Number Carrier::amplitude(const Integer& key) const { (void)circuit();return state_->amplitudes()->evaluate(key); }
Number Carrier::amplitude(std::string_view bits) const { return amplitude(AmplitudeEvaluator::parse(circuit(),bits)); }
Number Carrier::at(const Integer& key) const { return representation().at(key); }
Number Carrier::contract(const Predicate& filter) const { return contraction().sum(representation(), filter); }
Distribution Carrier::distribution(WeightSemantics semantics) const {
    if (is_quantum()) {
        if (semantics != WeightSemantics::squared_magnitude) throw std::invalid_argument("quantum distribution requires Born weights");
        return contraction().distribution(circuit());
    }
    return contraction().distribution(representation(), semantics);
}
SampleResult Carrier::sample(Integer shots, std::optional<Integer> seed, WeightSemantics semantics) const {
    if (shots<0) throw std::invalid_argument("negative shot count");
    return sampling().sample(distribution(semantics),std::move(shots),std::move(seed));
}
Carrier Carrier::materialize() const {
    (void)dynamics().design();
    if (is_quantum()) throw std::logic_error("quantum state materialization is not a stage-3 operation");
    auto next = std::make_shared<detail::CarrierState>(*state_);
    next->representation.map() = next->representation.map().materialize();
    return Carrier(next);
}
LayerReport Carrier::layer_statistics() const { (void)circuit();return state_->amplitudes()->layer_statistics(); }
FactorNetwork Carrier::factor_network(const Integer& key) const {
    AmplitudeEvaluator::validate(circuit(),key);
    std::vector<AdaptiveFactor> factors;
    const auto graph=FactorGraph::ket(circuit(),key,state_->optimizations);
    for(const auto& f:graph.factors()) factors.emplace_back(f,state_->optimizations);
    return FactorNetwork(std::move(factors),{},optimizations());
}
CarrierSession Carrier::session() const { return CarrierSession(*this); }
} // namespace carrier
