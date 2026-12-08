#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/execution/factor_network_options.hpp"
#include "carrier/dynamics/dynamics/front/dynamics_engine.hpp"
#include "carrier/representation/deferred/middle/representation_engine.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/sampling/deferred/back/sampling_engine.hpp"

namespace carrier {
namespace detail { struct CarrierState; }
class FactorNetwork;
class CarrierSession;
class SessionCompiler;

// Cross-engine entry point. Immutable snapshots; mutations belong to a session.
class Carrier final {
public:
    explicit Carrier(DynamicsParameters parameters = {}, CarrierMap representation = CarrierMap{Layout::automatic()},
                     Real phase = 0, Number tag = 0);
    Carrier(const Carrier&) = default;
    static Carrier quantum(Integer qubits, Integer basis = 0, DynamicsParameters parameters = {});
    static Carrier quantum(TensorTrain initial,DynamicsParameters parameters = {});
    Carrier with_optimizations(optimization::Policy policy) const;
    const optimization::Policy& optimizations() const;
    bool is_quantum() const;
    const RepresentationEngine& representation_engine() const;
    const QuantumCircuit& circuit() const;
    Carrier& operator=(const Carrier&) = delete;
    const DynamicsEngine& dynamics() const;
    const CarrierMap& representation() const;
    const ContractionEngine& contraction() const;
    const SamplingEngine& sampling() const;
    bool deleted() const;
    std::vector<Number> amplitudes(const std::vector<Integer>& keys) const;
    Number amplitude(const Integer& key) const;
    template<std::integral T> Number amplitude(T key) const { return amplitude(Integer(key)); }
    Number amplitude(std::string_view bits) const;
    Number at(const Integer& key) const;
    Number contract(const Predicate& filter = Predicate::every()) const;
    Distribution distribution(WeightSemantics semantics = WeightSemantics::squared_magnitude) const;
    SampleResult sample(Integer shots, std::optional<Integer> seed = {},
                        WeightSemantics semantics = WeightSemantics::squared_magnitude) const;
    Carrier materialize() const;
    CarrierSession session() const;
    LayerReport layer_statistics() const;
    FactorNetwork factor_network(const Integer& amplitude_key) const;
private:
    explicit Carrier(std::shared_ptr<const detail::CarrierState> state);
    const std::shared_ptr<const detail::CarrierState> state_;
    friend class SessionCompiler;
};
} // namespace carrier
