#pragma once
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include <mutex>
#include <atomic>
#include <functional>

namespace carrier {
namespace optimization {class ReducedTraceGraph;class FullTraceGraph;}
class PhaseBoundPlan;
// Product input -> commuting parity phases -> local output unitaries.
// A partial trace identifies ket/bra variables before lowering the phases.
// No interaction, coefficient, or small amplitude is truncated.
class PhaseTracePlan final {
public:
    static std::shared_ptr<const PhaseTracePlan> compile(const QuantumCircuit&, optimization::Policy = {});
    // Returns no decision without consuming RNG when the enclosure is too broad.
    std::optional<bool> choose(const Integer& mask,const Integer& pattern,std::size_t bit,
                               const std::function<Real()>& uniform) const;
    std::array<Integer,3> bound_stats() const;
    FactorGraph graph(const Integer& observed) const;
    Real mass(const Integer& mask,const Integer& pattern) const;
    std::array<Real,2> split(const Integer& mask,const Integer& pattern,
                            std::size_t bit,bool projective=false) const;
private:
    friend class optimization::ReducedTraceGraph;
    friend class optimization::FullTraceGraph;
    FactorGraph reduced_graph(const Integer&) const;
    std::optional<QuantumCircuit> source_;
    friend class PhaseBoundPlan;
    mutable std::once_flag bounds_once_;
    mutable std::shared_ptr<const PhaseBoundPlan> bounds_;
    mutable std::atomic<std::size_t> bound_queries_=0,bound_decisions_=0,bound_fallbacks_=0;
    struct Query;
    std::shared_ptr<const Query> query(const Integer& observed) const;
    optimization::Policy optimizations_;
    Integer register_mask_;
    std::vector<std::array<Complex,2>> input_;
    std::vector<std::array<Complex,4>> output_;
    PhasePolynomial phases_;
    mutable std::once_flag phase_once_;
    mutable std::vector<std::pair<Integer,Complex>> rotations_;
    mutable std::mutex mutex_;
    // Sampling reuses the same observed set across shots, independent of values.
    mutable std::map<Integer,std::shared_ptr<const Query>> queries_;
};
}
