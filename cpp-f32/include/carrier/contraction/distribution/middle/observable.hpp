#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <memory>
#include <span>
namespace carrier {
struct ObservableStatistics {
    std::size_t nodes=0, edges=0, cache_hits=0, boundary_hits=0, budget_misses=0;
    std::size_t gpu_batches=0, gpu_uploads=0, gpu_readbacks=0;
    std::size_t compactions=0, frontier_cells=0;
};
// Exact, bounded Heisenberg boundary. Each memo is a Pauli expectation at an
// immutable prefix, shared by all later queries. No sampling or epsilon pruning.
// A miss leaves the source operations intact for the caller's general fallback.
// Instances are movable and owned by one execution context (not thread-safe).
class ObservablePlan final {
public:
    explicit ObservablePlan(const QuantumCircuit&, optimization::Policy = {},
                            std::size_t max_nodes=16384);
    ~ObservablePlan();
    ObservablePlan(ObservablePlan&&) noexcept;
    ObservablePlan& operator=(ObservablePlan&&) noexcept;
    bool supported() const;
    // Transactional append: unsupported suffixes leave the old boundary intact.
    bool append(std::span<const QuantumOperation>);
    // Trace the old input subsystem and insert the specified computational basis
    // product state. Wires stay logical: no ever-growing purification register.
    bool replace_inputs(const Integer& mask, const Integer& basis=0);
    std::optional<std::vector<Real>> parities(const std::vector<Integer>&, bool allow_gpu=true);
    // Apply the same suffix repeatedly and return block-major parity snapshots.
    // Available for bounded complete frontiers; a miss leaves the plan unchanged.
    std::optional<std::vector<Real>> repeated_parities(std::span<const QuantumOperation>,
        const std::vector<Integer>& masks,std::size_t repetitions,bool allow_gpu=true);
    // Materialize a bounded complete Pauli frontier and retire the old suffix.
    // Returns false if the exact frontier/compilation exceeds this plan's budget.
    bool compact(bool allow_gpu=true);
    ObservableStatistics statistics() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Bounded observation-only rewrite. A miss preserves the original query.
std::optional<std::vector<Real>> observable_parities(const QuantumCircuit&,
    const std::vector<Integer>& masks, optimization::Policy = {}, bool allow_gpu = true);
}
