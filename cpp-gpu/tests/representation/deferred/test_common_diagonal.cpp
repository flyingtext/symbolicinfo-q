#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool value,std::source_location where=std::source_location::current()){if(!value)throw std::runtime_error("common diagonal slice check failed at "+std::to_string(where.line()));}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<std::max(Real(512)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-50").real()));}
auto execute(const QuantumCircuit& c,optimization::Policy policy={}){
#ifdef CARRIER_TEST_GPU
 return compile_slice_execution(c,0,false,policy);
#else
 return compile_slice_execution(c,0,policy);
#endif
}
int main(){try{
#ifdef CARRIER_TEST_GPU
 ComputeExecutor::select(ComputeBackend::cpu);
#endif
 std::vector<QuantumOperation> ops;
 for(unsigned q=0;q<3;++q)ops.emplace_back(Gate::h(q));
 ops.emplace_back(Gate::cx(0,1));
 ops.emplace_back(PhasePolynomial{{{0,Real(0.125)},{1,Real(0.2)},{3,Real(-0.15)},{7,Real(0.07)}}});
 ops.emplace_back(Gate::cx(0,1));
 for(unsigned q=0;q<3;++q)ops.emplace_back(Gate({Integer(q)},{Number(Number::decimal("0.6").real()),Number(Complex{0,Number::decimal("0.8").real()}),Number(Complex{0,Number::decimal("0.8").real()}),Number(Number::decimal("0.6").real())}));
 auto circuit=QuantumCircuit(3).appended_many(ops).with_layer_ends({3,6,9});
 auto front=CircuitSliceFront::prepare(circuit);check(front.graph.nodes().size()==3);
 SliceOptimizer optimizer(front.graph);auto held=optimizer.resume({100,0});check(!held.complete);
 auto done=optimizer.resume({100,4096});check(done.complete && done.replacements==3);
 SliceOptimizer ready(front.graph);check(ready.resume({100,4096}).complete);
 for(const auto& node:ready.graph().nodes())check(std::holds_alternative<DiagonalMixerSlicePayload>(node.slice.payload()));
 SliceBoundary boundary;for(unsigned q=0;q<3;++q){boundary.inputs.push_back({Integer(q),Integer(q)});boundary.outputs.push_back({Integer(q+3),Integer(q)});}
 const auto oracle=CarrierSlice::operations(boundary,ops);
 near(SliceReferenceEvaluator::value(CarrierSlice::composite(optimizer.graph()),0,0),SliceReferenceEvaluator::value(oracle,0,0));
 for(unsigned basis=0;basis<8;++basis){
  auto source=QuantumCircuit(3,basis).appended_many(ops).with_layer_ends({3,6,9});
  auto kernel=execute(source);check(bool(kernel));
  for(unsigned out=0;out<8;++out)near(Number(kernel->amplitudes()[out]),SliceReferenceEvaluator::value(oracle,basis,out));
 }
 auto compiled=circuit.compile();const auto before=SliceOptimizer::statistics();
 auto first=execute(compiled),second=execute(compiled);check(first && second);
 check(SliceOptimizer::statistics().optimizers==before.optimizers);
 const auto common=compile_slice_program(compiled);check(common.graph.nodes().size()==3);
 for(std::size_t i=0;i<3;++i)check(common.graph.nodes()[i].slice.origin().layer==Integer(i));
 auto altered=compiled.appended(Gate::x(1)).compile();check(SliceOptimizer::statistics().optimizers>before.optimizers);
 auto changed=execute(altered);check(bool(changed));for(unsigned k=0;k<8;++k)near(changed->evaluate(k),first->evaluate(k^2));
 check(!execute(compiled,optimization::Policy{}.with("0101",false)));
 auto other=execute(compiled,optimization::Policy{}.with("0151",false));check(bool(other));for(unsigned k=0;k<8;++k)near(other->evaluate(k),first->evaluate(k));
 // Generic binding also consumes the lowered operator and preserves complex phase.
 for(unsigned k=0;k<8;++k){auto graph=FactorGraph::ket(circuit,k);near(FactorContraction(graph).contracted().result(),first->evaluate(k));}
 bool lower=false,back=false;for(const auto& rule:circuit::Registry::statistics()){
  if(rule.id=="diagonal-product-mixer-lowering")lower=rule.applied>0;
  if(rule.id=="diagonal-product-mixer-execution")back=rule.applied>0;
 }check(lower && back);
 std::cout<<"common diagonal slices: open basis equivalence, CX frame, layers, budget resume, snapshot cache, policy, generic binding passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
