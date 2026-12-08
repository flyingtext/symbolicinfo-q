#pragma once
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <string_view>
#include "carrier/contraction/deferred/back/layer_plan.hpp"
#include "carrier/contraction/individual/back/amplitude_boundary_plan.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/contraction/individual/middle/query_peeler.hpp"
#include "carrier/contraction/individual/back/reverse_suffix_cache.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"

namespace carrier {
class GaussPhasePlan;
class AmplitudePlan final {
public:
    explicit AmplitudePlan(const QuantumCircuit& circuit,optimization::Policy policy={});
    Number evaluate(const Integer& key) const;
    std::vector<Number> evaluate_many(const std::vector<Integer>& keys) const;
    LayerPlan::Stats layer_statistics() const {auto stats=layers_?layers_->statistics():LayerPlan::Stats{};stats.parent_uses_layers=layer_execution_;return stats;}
    Integer peeled_operations() const {return peeler_?peeler_->removed():Integer(0);}
    ReverseSuffixCache::Stats suffix_statistics() const {return suffix_?suffix_->stats():ReverseSuffixCache::Stats{};}
private:
    optimization::Policy optimizations_;
    mutable ContractionPlan::FloatSession floating_;
    std::optional<FactorGraph> pinned_front_;
    std::shared_ptr<const AmplitudeBoundaryPlan> boundary_;
    optimization::Policy query_policy_;
    std::shared_ptr<const GaussPhasePlan> gauss_;
    QuantumCircuit source_;
    std::shared_ptr<DiagonalMixerKernel> slice_execution_;
    std::optional<ProductStateSum> product_;
    bool wide_=false;
    std::optional<QueryPeeler> peeler_;
    std::shared_ptr<ReverseSuffixCache> suffix_;
    bool layer_execution_=false;
    std::shared_ptr<const LayerPlan> layers_;
    FactorGraph graph_;
    FactorContraction frontier_;
    std::shared_ptr<const ConditionalPlanCache> queries_;
};
// Single-ket contraction: preserves complex phase and does not normalize filters.
class AmplitudeEvaluator final {
public:
    static void validate(const QuantumCircuit& circuit, const Integer& key);
    static Integer parse(const QuantumCircuit& circuit, std::string_view bits);
    static FactorContraction contraction(const QuantumCircuit& circuit, const Integer& key,
                                         RepresentationPolicy policy = {});
    static Number evaluate(const QuantumCircuit& circuit, const Integer& key);
    static std::vector<Number> evaluate_many(const QuantumCircuit& circuit, const std::vector<Integer>& keys);
    static Number evaluate(const QuantumCircuit& circuit, std::string_view bits);
};
} // namespace carrier
