#pragma once
#include <set>
#include <array>
#include <limits>
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {class IndependentComponents;}
namespace carrier {
// Variable elimination, preserving all uncontracted factors in each checkpoint.
class FactorContraction final {
public:
    explicit FactorContraction(const FactorGraph& graph, RepresentationPolicy policy = {});
    FactorContraction advance(Integer variables) const;
    // Bound local frontier width, retaining every physical output for later queries.
    static FactorContraction prepare_queries(const FactorGraph&, std::size_t max_scope = 16,bool search = false, optimization::Policy optimizations = {});
    FactorContraction with_observations(const FactorGraph&) const;
    std::array<Number,2> split(const Integer& variable) const;
    std::optional<Number> product_mass(const std::vector<Integer>& outputs,const Integer& mask,const Integer& pattern) const;
    FactorContraction contracted(const std::set<Integer>& retained = {},
        std::size_t max_scope = std::numeric_limits<std::size_t>::max(),
        std::size_t memo_units = 0,const Integer& workspace_bytes = 0) const;
    const std::vector<AdaptiveFactor>& factors() const { return factors_; }
    bool complete() const;
    Number result() const;
    Integer eliminated() const { return eliminated_; }
    Integer peak_entries() const { return peak_entries_; }
    Integer walsh_steps() const { return walsh_steps_; }
    Integer dd_steps() const { return dd_steps_; }
    static Real mass(const QuantumCircuit&, const std::vector<Predicate>& conditions = {}, optimization::Policy optimizations = {});
private:
    friend class optimization::IndependentComponents;
    std::optional<Number> product_mass_impl(const std::vector<Integer>&,const Integer&,const Integer&) const;
    std::optional<FactorContraction> contract_components(const std::set<Integer>&,std::size_t,std::size_t,const Integer&) const;
    FactorContraction contracted_refined(const std::set<Integer>&,std::size_t,std::size_t,const Integer&) const;
    struct PlanCache;
    std::shared_ptr<PlanCache> plans_;
    std::vector<AdaptiveFactor> factors_;
    RepresentationPolicy policy_;
    Integer walsh_steps_ = 0, dd_steps_ = 0;
    Integer eliminated_ = 0, peak_entries_ = 0;
    Integer step(const Integer& budget, const std::set<Integer>& retained = {},
                 std::size_t max_scope = std::numeric_limits<std::size_t>::max());
};
} // namespace carrier
