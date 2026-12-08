#pragma once
#include "carrier/common/optimization/policy.hpp"
#include <array>
#include <mutex>
#include "carrier/representation/deferred/middle/carrier_map.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"

namespace carrier {
enum class WeightSemantics { nonnegative_weights, squared_magnitude };
class ChainPhasePlan;
class ContractionEngine;
class ProbabilityContraction;
class LazyProductBranch;
class DecisionSamplingTable;

// Immutable normalized distribution with a lazily shared contraction frontier.
class Distribution final {
public:
    const optimization::Policy& optimizations() const {return optimizations_;}
    std::shared_ptr<const ChainPhasePlan> chain_sampling_plan() const;
    const Real& total_mass() const noexcept { return total_mass_; }
    std::pair<Integer, Integer> key_bounds() const; // Finite half-open sampling domain.
    Real probability(const Predicate& event) const;
    std::shared_ptr<const DecisionSamplingTable> sampling_table() const;
    std::vector<Real> probabilities(const std::vector<Predicate>& events) const;
    // Probabilities of the two half-open halves of [lower,upper).
    std::shared_ptr<LazyProductBranch> lazy_split(const Integer& lower,const Integer& upper) const;
    // Sampling weights may omit a common positive scale.
    std::array<Real,2> sampling_split(const Integer& lower,const Integer& upper) const;
    std::array<Real,2> probability_split(const Integer& lower,const Integer& upper) const;
    // Certified choices consume one draw; an unavailable choice consumes none.
    std::optional<bool> bounded_choice(const Integer& lower,const Integer& upper,const std::function<Real()>&) const;
    std::map<std::string,Integer> contraction_statistics() const;
    Real marginal(Integer mask, Integer pattern) const;
    Distribution conditioned(Predicate event) const;
    Number expectation(const std::function<Number(const Integer&)>& observable) const;
    Real parity_expectation(Integer mask) const;
private:
    Distribution(QuantumCircuit source, std::vector<Predicate> conditions, Real total,optimization::Policy policy={});
    struct SamplingPlanMemo {
        std::mutex mutex, build_mutex;
        std::optional<std::size_t> budget;
        std::shared_ptr<const ChainPhasePlan> plan;
    };
    // Copies of this immutable distribution share successful and negative results.
    std::shared_ptr<SamplingPlanMemo> sampling_plan_=std::make_shared<SamplingPlanMemo>();
    std::shared_ptr<const QuantumCircuit> quantum_;
    std::shared_ptr<ProbabilityContraction> contraction_;
    Distribution(CarrierMap source, WeightSemantics semantics, std::vector<Predicate> conditions, Real total,optimization::Policy policy={});
    struct WeightedEntry {Integer key;Real weight;std::size_t ordinal;};
    struct MapIndex {std::once_flag once;std::vector<WeightedEntry> entries;};
    std::shared_ptr<MapIndex> map_index_=std::make_shared<MapIndex>();
    const std::vector<WeightedEntry>& indexed_weights() const;
    CarrierMap source_;
    WeightSemantics semantics_;
    std::vector<Predicate> conditions_;
    Real total_mass_;
    optimization::Policy optimizations_;
    friend class ContractionEngine;
};
} // namespace carrier
