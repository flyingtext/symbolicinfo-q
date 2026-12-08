#include "carrier/contraction/individual/back/diagonal_mixer_binding.hpp"
#include "contraction/individual/middle/phase-direct/strategy.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "contraction/individual/back/phase-stream/command.hpp"
#include "representation/deferred/front/auto-diagonal/strategy.hpp"
#include "contraction/individual/back/cpu-product-table/strategy.hpp"
#include "contraction/deferred/back/multi-phase/command.hpp"
#include "contraction/deferred/back/phase-lowering-cache/proxy.hpp"
#include "contraction/deferred/back/rx-arithmetic/strategy.hpp"
#include "contraction/individual/back/compensated/strategy.hpp"
#include "contraction/deferred/middle/phase-hoist/command.hpp"
#include "contraction/individual/back/phase-result-cache/proxy.hpp"
#include "contraction/individual/back/cpu-mode/strategy.hpp"
#include "contraction/deferred/back/uniform-input/strategy.hpp"
#include "contraction/individual/back/phase-release/strategy.hpp"
#include "contraction/individual/back/rx-distance/strategy.hpp"
#include "contraction/deferred/back/cpu-axis-tile/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include <cmath>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <string_view>
#include "carrier/common/execution/compute_backend.hpp"
namespace carrier {
namespace {
Complex add(const Complex& a,const Complex& b) {return {Real(a.real+b.real),Real(a.imag+b.imag)};}
Complex mul(const Complex& a,const Complex& b) {
    return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};
}
}
std::shared_ptr<DiagonalMixerKernel> DiagonalMixerKernel::compile_impl(const CircuitSliceProgram& program,std::size_t extra_bytes_per_state,bool point_queries,optimization::Policy policy) {
    const auto& circuit=program.circuit;
    const optimization::NumericBitOperations bits(policy);
    if(circuit.initial_state() || circuit.qubits()<1) return {};
    const auto width=detail::index(circuit.qubits());
    constexpr auto base_bytes=3*sizeof(Complex);
    const bool gpu_queries=point_queries && is_gpu_backend(ComputeExecutor::selected());
    const auto block_width=optimization::PhaseStream::block_width(gpu_queries,width);
    if(!gpu_queries && (extra_bytes_per_state>std::numeric_limits<std::size_t>::max()-base_bytes ||
       (Integer(1)<<width)>WorkspaceBudget::automatic(policy)/(base_bytes+extra_bytes_per_state))) return {};
    auto plan=std::shared_ptr<DiagonalMixerKernel>(new DiagonalMixerKernel);
    plan->optimizations_=std::move(policy);
    if(plan->optimizations_.enabled("0145"))plan->gpu_lowering_=std::make_shared<optimization::CachedPhaseLowering>();
    else plan->gpu_lowering_=std::make_shared<optimization::DirectPhaseLowering>();
    plan->width_=width;plan->block_width_=block_width;plan->input_.resize(width);
    if(block_width) {
        if(plan->optimizations_.enabled("0129")) plan->streamed_results_=std::make_shared<optimization::CachedPhaseResults>();
        else plan->streamed_results_=std::make_shared<optimization::DirectPhaseResults>();
    }
    // Bind only the common Middle's operator payloads. No raw-circuit recognition
    // or CX/phase algebra is performed by this device execution layer.
    std::vector<MixerMatrix> initial(width,mixer_identity());
    std::size_t phase_work=0;
    for(const auto& node:program.graph.nodes()) {
        const auto& slice=node.slice;
        if(!(slice.scale()==Number(1)) || !slice.residual().empty() || !slice.boundary().parameters.empty())return {};
        const auto* payload=std::get_if<DiagonalMixerSlicePayload>(&slice.payload());
        if(!payload)return {};
        std::vector<std::size_t> wires;
        for(std::size_t q=0;q<slice.boundary().inputs.size();++q){
            const auto& in=slice.boundary().inputs[q];const auto& out=slice.boundary().outputs[q];
            if(!in.wire || in.wire!=out.wire)return {};wires.push_back(detail::index(*in.wire));
        }
        auto mask=[&](Integer m){Integer global=0;while(m!=0){const auto q=boost::multiprecision::lsb(m);global|=Integer(1)<<wires.at(q);m&=m-1;}return global;};
        auto& product=plan->layers_.empty()?initial:plan->layers_.back().output;
        for(std::size_t q=0;q<wires.size();++q)product[wires[q]]=mixer_product(payload->input[q],product[wires[q]]);
        bool identity=wires.size()==width;for(std::size_t q=0;q<wires.size();++q)identity=identity && wires[q]==q;
        for(const auto& source:payload->layers){
            if(identity){plan->layers_.push_back(source);continue;}
            Layer layer;layer.numeric_phase.configure(Integer(width),plan->optimizations_);layer.output.assign(width,mixer_identity());
            source.numeric_phase.each([&](const Integer& m,const Real& a){layer.numeric_phase.add(mask(m),a);});
            for(const auto& [m,a]:source.phase.angles)layer.phase.angles.emplace(mask(m),a);
            for(const auto& [m,a]:source.phase.exact_angles)layer.phase.exact_angles.emplace(mask(m),a);
            for(const auto& [m,a]:source.log_scales)layer.log_scales.emplace(mask(m),a);
            for(std::size_t q=0;q<wires.size();++q)layer.output[wires[q]]=source.output[q];
            plan->layers_.push_back(std::move(layer));
        }
        phase_work+=payload->phase_work;
    }
    if(plan->layers_.empty() || (phase_work<32 && width>10))return {};
    for(std::size_t q=0;q<width;++q){const auto basis=bits.test(circuit.basis(),q)?1:0;plan->input_[q]={initial[q][basis],initial[q][2+basis]};}
    // Sparse product boundaries already have cheaper point-query paths.
    for(const auto& pair:plan->input_) for(const auto& value:pair)
        if(value.real==0 && value.imag==0) return {};
    if(plan->layers_.size()==1) for(const auto& matrix:plan->layers_[0].output) for(const auto& value:matrix)
        if(value.real==0 && value.imag==0) return {};
    if(block_width && plan->layers_.size()!=1) return {};
    if(plan->optimizations_.enabled("0151") && plan->layers_.size()>1 && width<=10) {
        auto coefficients=[](const auto& layer) {
            auto values=layer.phase.angles;
            layer.numeric_phase.each([&](const Integer& mask,const Real& value){values[mask]+=value;});
            return values;
        };
        const auto first=coefficients(plan->layers_.front());
        plan->repeated_diagonal_=std::all_of(plan->layers_.begin()+1,plan->layers_.end(),[&](const auto& layer) {
            return coefficients(layer)==first && layer.phase.exact_angles==plan->layers_.front().phase.exact_angles &&
                layer.log_scales==plan->layers_.front().log_scales;
        });
    }
    return plan;
}
}

namespace carrier {
std::shared_ptr<DiagonalMixerKernel> bind_diagonal_mixer(const CircuitSliceProgram& program,std::size_t extra_bytes,bool point_queries){
    return optimization::phase_direct(program.graph.context().policy).execute({program,extra_bytes,point_queries,program.graph.context().policy});
}
}
