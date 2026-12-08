#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#ifdef CARRIER_TEST_GPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
#include <complex>
#include <iostream>
#include <random>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("structure check at "+std::to_string(l.line()));}
std::complex<double> value(const Number& n){auto z=n.complex();return {double(z.real),double(z.imag)};}
void near(const Number& a,const Number& b){check(std::abs(value(a)-value(b))<2e-4);}
SliceBoundary boundary(std::size_t n){SliceBoundary b;for(std::size_t q=0;q<n;++q){b.inputs.push_back({(Integer(1)<<80)+q,Integer(q)});b.outputs.push_back({(Integer(1)<<80)+n+q,Integer(q)});}return b;}
void equivalent(const CarrierSlice& source,const CarrierSlice& next,unsigned n){
    for(unsigned x=0;x<(1u<<n);++x)for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(source,x,y),SliceReferenceEvaluator::value(next,x,y));
    check(source.boundary()==next.boundary());check(source.context()==next.context());check(source.origin().revision==next.origin().revision);check(source.origin().operations==next.origin().operations);check(source.origin().layer==next.origin().layer);check(source.origin().family==next.origin().family);
}
void execution(const std::vector<QuantumOperation>& ops,unsigned n,std::string_view family){
    const auto source=CarrierSlice::operations(boundary(n),ops);const auto circuit=QuantumCircuit(n).with_operations(ops);
    const auto program=compile_slice_program(circuit);check(program.graph.nodes().size()==1);check(program.graph.nodes()[0].slice.origin().family==family);
    for(unsigned x=0;x<(1u<<n);++x){
        const auto graph=FactorGraph::ket_open(QuantumCircuit(n,Integer(x)).with_operations(ops));FactorContraction contraction(graph);
        for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(source,x,y),contraction.with_observations(graph.observations({Predicate::subcube((Integer(1)<<n)-1,y)})).contracted().result());
    }
    Number expected=0;for(unsigned y=0;y<(1u<<n);y+=2){const auto a=SliceReferenceEvaluator::value(source,0,y);expected=expected+a*conjugate(a);}
    near(expected,FactorContraction(FactorGraph::born(circuit,{Predicate::subcube(1,0)})).contracted().result());
    AmplitudePlan amplitude(circuit);
    for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(source,0,y),amplitude.evaluate(y));
#ifdef CARRIER_TEST_GPU
    ComputeExecutor::select(ComputeBackend::gpu);
    AmplitudePlan gpu_amplitude(circuit);
    for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(source,0,y),gpu_amplitude.evaluate(y));
    ComputeExecutor::select(ComputeBackend::cpu);
#endif
    const auto compiled=compile_slice_program(circuit.compile());
    for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(source,0,y),SliceReferenceEvaluator::value(CarrierSlice::composite(compiled.graph),0,y));
}

void scheduling(const std::vector<QuantumOperation>& ops,unsigned n){
    const auto circuit=QuantumCircuit(n).with_operations(ops);
    auto front=CircuitSliceFront::prepare(circuit);SliceOptimizer optimizer(front.graph);
    check(!optimizer.resume({100,0}).complete);check(optimizer.resume({100,65536}).complete);
    const auto source=CarrierSlice::operations(boundary(n),ops);
    const auto split=circuit.with_layer_ends({ops.size()/2,ops.size()});
    auto program=compile_slice_program(split);
    for(const auto& node:program.graph.nodes())check(node.slice.origin().layer.has_value());
    for(unsigned x=0;x<(1u<<n);++x)for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(source,x,y),SliceReferenceEvaluator::value(CarrierSlice::composite(program.graph),x,y));
}
