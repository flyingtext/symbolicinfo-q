#include "carrier/representation/deferred/middle/dense-phase-coefficients/strategy.hpp"
#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
#include <array>
#include "carrier/contraction/deferred/middle/slice_execution.hpp"
#include "carrier/representation/deferred/front/circuit_slice_front.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <atomic>
#include <mutex>
namespace carrier {
namespace optimization {class BuildPhaseDirect;class PhaseStream;}
namespace optimization {class PhaseResultQuery;class PhaseLoweringQuery;}
// Bounded contraction for product input -> (diagonal block -> local gates)*.
// Closed CX networks are tracked as parity maps, never expanded into matrices.
// Compilation stays deferred; tables are built only when evaluating the plan.
class DiagonalMixerKernel final {
public:
    const std::vector<Complex>& amplitudes() const;
    Number evaluate(const Integer&) const;
    std::vector<Number> evaluate_many(const std::vector<Integer>&) const;
    std::size_t layer_count() const {return layers_.size();}
private:
    friend class optimization::BuildPhaseDirect;
    friend class optimization::PhaseStream;
    static std::shared_ptr<DiagonalMixerKernel> compile_impl(const CircuitSliceProgram&,std::size_t,bool,optimization::Policy);
    optimization::Policy optimizations_;
    using Layer = DiagonalMixerLayer;
    std::size_t width_=0,block_width_=0;
    std::vector<Layer> layers_;
    bool repeated_diagonal_=false;
    std::vector<std::array<Complex,2>> input_;
    std::shared_ptr<const optimization::PhaseResultQuery> streamed_results_;
    mutable std::once_flag input_once_, output_once_;
    std::shared_ptr<const optimization::PhaseLoweringQuery> gpu_lowering_;
    mutable std::atomic<bool> input_ready_{false}, output_ready_{false};
    mutable std::vector<Complex> phased_, result_;
    void apply_diagonal(const Layer&,std::vector<Complex>&,const Complex* uniform_input=nullptr) const;
    std::vector<Complex> initial_phase() const;
    std::vector<Complex> product_input() const;
    std::vector<Number> evaluate_points(const std::vector<Integer>&) const;
    std::vector<Number> evaluate_stream_blocks(const std::vector<Integer>&) const;
    std::vector<Number> evaluate_streamed(const std::vector<Integer>&) const;
    void prepare_input() const;
    void prepare_output() const;
    std::shared_ptr<const std::vector<PhaseComputeLayer>> gpu_layers() const;
};
}
