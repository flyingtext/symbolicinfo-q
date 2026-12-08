#pragma once
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <mutex>
#include <deque>
#include <atomic>
namespace carrier::optimization {class PrepareReverseSuffix;}
namespace carrier {
// Snapshot-owned reverse circuit suffix, keyed only by its active output bits.
class ReverseSuffixCache final {
public:
    struct Stats {Integer hits=0,misses=0,evictions=0,entries=0,cells=0,operations=0;};
    explicit ReverseSuffixCache(QuantumCircuit,std::size_t max_wires=8,std::size_t max_operations=32,std::size_t max_cells=16384,optimization::Policy policy={});
    bool active() const {return start_<source_.operations().size();}
    QuantumCircuit prefix() const;
    FactorGraph observations(const FactorGraph& prefix,const Integer& key) const;
    Stats stats() const;
private:
    friend class optimization::PrepareReverseSuffix;
    void prepare(std::size_t max_wires,std::size_t max_operations);
    using Boundary=std::vector<Number>;
    optimization::Policy optimizations_;
    QuantumCircuit source_;
    std::size_t start_,max_cells_;
    std::vector<Integer> wires_;
    mutable std::mutex mutex_;
    mutable std::map<Integer,std::shared_ptr<const Boundary>> entries_;
    mutable std::deque<Integer> order_;
    mutable std::size_t cells_=0;
    mutable std::atomic<std::size_t> hits_{0},misses_{0},evictions_{0};
    std::shared_ptr<const Boundary> boundary(const Integer&) const;
};
}
