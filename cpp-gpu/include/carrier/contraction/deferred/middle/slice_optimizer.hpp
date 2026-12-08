#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include "carrier/representation/deferred/front/circuit_slice_front.hpp"
#include <deque>
#include <functional>
#include <set>
namespace carrier {
struct SliceOptimizationBudget {
    std::size_t attempts = 1024;
    std::size_t cells = 65536;
};
// Process-wide diagnostic totals; rounds are worklist waves, not resume calls.
struct SliceOptimizationStatistics {
    std::size_t optimizers=0, rounds=0, max_rounds=0, attempts=0, lowerings=0, liftings=0;
    std::size_t empty=0, partial=0, cell_budget=0, terminal=0, no_rule=0, non_improving=0;
};
struct SliceOptimizationProgress {
    std::size_t attempts = 0, replacements = 0;
    bool complete = false, cancelled = false;
};
// This object is the resumable checkpoint: graph, dirty worklist and rejected
// attempts remain together. Context and snapshot provenance cannot be switched.
class SliceOptimizer final {
public:
    explicit SliceOptimizer(SliceGraph);
    static SliceOptimizationStatistics statistics();
    std::size_t rounds() const { return rounds_; }
    SliceOptimizationProgress resume(SliceOptimizationBudget = {}, std::function<bool()> cancelled = {});
    const SliceGraph& graph() const { return graph_; }
    bool complete() const { return pending_.empty() && blocked_cells_.empty(); }
private:
    SliceGraph graph_;
    std::size_t round_remaining_=0, rounds_=0;
    std::deque<Integer> pending_;
    std::set<Integer> queued_;
    std::map<Integer, std::size_t> blocked_cells_;
    std::map<Integer,std::size_t> positions_;
    std::map<Integer,std::set<Integer>> consumers_;
    void enqueue(std::size_t);
};
CircuitSliceProgram compile_slice_program(const QuantumCircuit&, optimization::Policy = {});
}
