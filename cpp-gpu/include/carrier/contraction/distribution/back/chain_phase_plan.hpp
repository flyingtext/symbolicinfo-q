#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <functional>
#include <mutex>
#include <span>
#include "carrier/common/execution/workspace_budget.hpp"
namespace carrier {
class DiagonalMixerKernel;
struct FrontierComputePlan;
namespace optimization {class BuildChainPhase;}
// Exact block-chain contraction of product -> parity phase -> local gates.
// Tracing unmeasured blocks cancels their unitary gates and diagonal phases.
// Only the current block and its immediate neighbour remain coherent.
class ChainPhasePlan final {
public:
    static bool enabled(optimization::Policy policy={});
    static std::shared_ptr<const ChainPhasePlan> compile(const QuantumCircuit&,optimization::Policy policy={});
    // One sampling call owns this cache. Numeric prefix states never mutate IR.
    class PrefixCache {
        friend class ChainPhasePlan;
        struct State {std::vector<Complex> branches;std::array<Real,2> mass;};
        const ChainPhasePlan* owner;
        std::size_t limit,used=0;
        WorkspaceBudget::Reservation reservation;
        std::mutex mutex;
        std::map<std::pair<std::size_t,Integer>,std::shared_ptr<const State>> entries;
        PrefixCache(const ChainPhasePlan* plan,WorkspaceBudget::Reservation lease):owner(plan),limit(lease.bytes()),reservation(std::move(lease)){}
    };
    std::unique_ptr<PrefixCache> prefix_cache(std::size_t wave_capacity) const;
    // choose(qubit,p_zero) selects the observed bit. No state truncation is used.
    Integer sample(const std::function<bool(std::size_t,const Real&)>& choose) const;
    std::vector<Integer> sample_batch(std::size_t count,
        const std::function<bool(std::size_t,std::size_t,const Real&)>& choose,PrefixCache* cache=nullptr) const;
    std::size_t gpu_batch_capacity(std::size_t requested) const;
    std::optional<std::vector<Integer>> sample_gpu(std::span<const std::array<std::uint32_t,4>> seeds,bool indexed) const;
    std::size_t blocks() const {return !components_.empty()?components_.size():frontier_.empty()?blocks_.size():frontier_.size();}
    bool uses_vertex_frontier() const {return !frontier_.empty();}
    std::size_t block_width() const {return width_;}
    std::size_t parallelism() const;
    std::size_t workspace_bytes() const {return scratch_bytes_;}
    std::size_t required_workspace_bytes() const {return table_bytes_+scratch_bytes_;}
private:
    friend class optimization::BuildChainPhase;
    std::shared_ptr<const FrontierComputePlan> gpu_plan() const;
    mutable std::once_flag gpu_once_;
    mutable std::shared_ptr<const FrontierComputePlan> gpu_plan_;
    Integer sample_unreserved(const std::function<bool(std::size_t,const Real&)>&) const;
    std::vector<Integer> sample_batch_unreserved(std::size_t,
        const std::function<bool(std::size_t,std::size_t,const Real&)>&,PrefixCache*) const;
    static std::shared_ptr<const ChainPhasePlan> compile_impl(const QuantumCircuit&,optimization::Policy);
    static std::shared_ptr<const ChainPhasePlan> compile_components(const QuantumCircuit&,optimization::Policy);
    struct Component {
        std::vector<std::size_t> qubits;
        std::shared_ptr<DiagonalMixerKernel> kernel;
        mutable std::once_flag once;
        mutable std::vector<Real> mass;
    };
    std::vector<std::shared_ptr<Component>> components_;
    void prepare_component(const std::shared_ptr<Component>&) const;
    Integer sample_components(const std::function<bool(std::size_t,const Real&)>&) const;
    optimization::Policy optimizations_;
    struct Edge {
        std::size_t left=0,right=0;
        std::map<std::pair<std::size_t,std::size_t>,Real> angles;
        mutable std::vector<Complex> values;
    };
    struct Block {
        std::vector<std::size_t> qubits;
        std::vector<std::array<Complex,2>> input;
        std::vector<std::array<Complex,4>> output;
        std::vector<std::pair<std::size_t,Real>> phases;
        std::shared_ptr<Edge> edge;
        mutable std::vector<Complex> boundary;
    };
    struct FrontierStep {
        std::size_t qubit=0,position=0;
        std::vector<std::array<Complex,2>> input;
        std::array<Complex,4> output;
        std::vector<std::pair<std::size_t,Complex>> phases;
    };
    std::vector<FrontierStep> frontier_;
    Integer sample_frontier(const std::function<bool(std::size_t,const Real&)>& choose) const;
    std::vector<Block> blocks_;
    std::size_t width_=0,scratch_bytes_=0,table_bytes_=0;
    mutable std::once_flag once_;
    void prepare() const;
};
}
