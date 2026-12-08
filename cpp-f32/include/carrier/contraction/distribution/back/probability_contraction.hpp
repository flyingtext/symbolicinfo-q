#pragma once
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <atomic>
#include "carrier/contraction/distribution/middle/lifting/temporal_separator.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include <mutex>
#include "carrier/contraction/distribution/back/phase_mass_plan.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"

namespace carrier {
class GaussPhasePlan;
namespace optimization {class PhaseGraphSource;}
// Lazy immutable contraction frontier, shared by copies of a distribution.
class ProbabilityContraction final {
public:
    ProbabilityContraction(QuantumCircuit source,std::vector<Predicate> conditions,optimization::Policy policy={});
    Real mass(const Predicate& event) const;
    std::optional<bool> bounded_choice(const Predicate&,std::size_t,const std::function<Real()>&) const;
    std::array<Integer,3> phase_bound_stats() const;
    std::array<Real,2> split(const Predicate& parent,const Integer& bit) const;
    std::array<Real,2> conditional_split(const Predicate& parent,const Integer& bit) const;
    ConditionalPlanCache::Stats query_stats() const;
    Integer decision_nodes() const;
    std::shared_ptr<const DecisionSamplingTable> sampling_table() const;
    // Prefer a retained phase-mass plan for dense spectra, only when executable.
    // A declined alternative leaves chain sampling available.
    bool prefer_phase_mass_sampling() const;
    bool uses_gauss() const;
    std::shared_ptr<LazyProductBranch> lazy_split(const Predicate&,std::size_t bit) const;
    ProductMassSource::Stats lazy_stats() const;
private:
    std::shared_ptr<const TemporalSeparatorPlan> temporal() const;
    mutable std::atomic<bool> temporal_ready_{false};
    mutable std::shared_ptr<const TemporalSeparatorPlan> temporal_;
    std::shared_ptr<const PhaseTracePlan> phase_trace() const;
    mutable std::once_flag trace_once_;
    mutable std::shared_ptr<const PhaseTracePlan> trace_;
    Real mass_reusable(const Predicate&) const;
    std::array<Real,2> split_reusable(const Predicate&,const Integer&) const;
    std::array<Real,2> conditional_split_reusable(const Predicate&,const Integer&) const;
    std::shared_ptr<const GaussPhasePlan> gauss_phase() const;
    mutable std::once_flag gauss_once_;
    mutable std::shared_ptr<const GaussPhasePlan> gauss_;
    std::shared_ptr<const PhaseMassPlan> phase_mass() const;
    mutable std::once_flag phase_once_,phase_table_once_;
    mutable std::shared_ptr<const DecisionSamplingTable> phase_table_;
    mutable std::shared_ptr<const PhaseMassPlan> phase_;
    struct Prepared { std::shared_ptr<const FactorGraph> graph; FactorContraction frontier; std::optional<ProductStateSum> product; ConditionalPlanCache queries; std::optional<DecisionMassPlan> decision; std::shared_ptr<const ProductMassSource> lazy; };
    std::shared_ptr<const Prepared> prepare(bool allow_product=true) const;
    mutable std::shared_ptr<const ConditionalPlanCache> sampling_;
    mutable std::shared_ptr<const DecisionSamplingTable> initial_table_;
    mutable std::atomic<bool> initial_table_checked_{false};
    QuantumCircuit source_;
    std::vector<Predicate> conditions_;
    optimization::Policy optimizations_;
    std::shared_ptr<const optimization::PhaseGraphSource> graph_source_;
    mutable std::shared_ptr<const Prepared> prepared_, fallback_;
};
} // namespace carrier
