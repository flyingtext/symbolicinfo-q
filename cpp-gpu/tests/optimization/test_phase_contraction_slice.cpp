#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "../../src/representation/deferred/front/parity-phase-batch/command.hpp"
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
#include "carrier/contraction/deferred/middle/lifting/phase_slice.hpp"
#include "carrier/contraction/deferred/back/slice_binding.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <complex>
#ifdef PHASE_SLICE_GPU
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#endif
#include <chrono>
#include <fstream>
#include <iostream>
#include <regex>
#include <source_location>
using namespace carrier;
using C=std::complex<double>;
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("phase frontend check failed at line "+std::to_string(loc.line()));}
double real(const Real& v){return static_cast<double>(v);}
std::vector<C> oracle(unsigned n,const std::vector<SessionOperation>& ops){
 std::vector<C> state(1u<<n);state[0]=1;
 for(const auto& op:ops){
  std::optional<Gate> temporary;const Gate* gate=std::get_if<Gate>(&op);
  if(const auto* cx=std::get_if<DeferredCX>(&op)){temporary=Gate::cx(cx->control,cx->target);gate=&*temporary;}
  if(gate){auto next=std::vector<C>(state.size());auto dim=1u<<gate->targets().size();
   for(unsigned x=0;x<state.size();++x){unsigned col=0,base=x;for(unsigned j=0;j<gate->targets().size();++j){auto q=detail::index(gate->targets()[j]);col|=((x>>q)&1)<<j;base&=~(1u<<q);}
    for(unsigned r=0;r<dim;++r){unsigned y=base;for(unsigned j=0;j<gate->targets().size();++j)y|=((r>>j)&1)<<detail::index(gate->targets()[j]);auto z=gate->matrix()[r*dim+col].complex();next[y]+=C(real(z.real),real(z.imag))*state[x];}}
   state=std::move(next);
  }else if(const auto* p=std::get_if<PhasePolynomial>(&op)){
   for(unsigned x=0;x<state.size();++x){double angle=0;for(const auto& [m,a]:p->angles)angle+=(std::popcount(x&detail::index(m))%2?-1:1)*real(a);for(const auto& [m,a]:p->exact_angles)angle+=(std::popcount(x&detail::index(m))%2?-1:1)*real(a.evaluate());state[x]*=std::exp(C(0,angle));}
  }else if(const auto* filter=std::get_if<QuantumFilter>(&op))for(unsigned x=0;x<state.size();++x)if(!filter->event.matches(Integer(x)))state[x]=0;
 }
 return state;
}
void compare(const std::vector<C>& a,const std::vector<C>& b){check(a.size()==b.size());for(unsigned i=0;i<a.size();++i)check(std::abs(a[i]-b[i])<2e-5);}

int main(){try {
 // Compare the phase rule itself, independent of general region contraction.
 auto on=optimization::Policy{}.with("0076",false),off=on.with("0176",false);
 std::vector<QuantumOperation> block;
 for(unsigned i=0;i<8;++i){
  PhasePolynomial phase;for(unsigned mask=1;mask<8;++mask)phase.angles[mask]=Real(mask+i)/Real(256);
  block.emplace_back(std::move(phase));
  if(i==3)block.emplace_back(Gate::cx(0,1));
 }
 auto slice=PhaseSliceLowering::apply(block,4,on);check(bool(slice));check(slice->consumed==block.size());check(std::get<PhaseSlicePayload>(slice->slice.payload()).support.size()==3);check(slice->slice.residual().size()==1);
 check(!PhaseSliceLowering::apply(block,4,off));
 // The local operator is verified for every input basis assignment, independently of an incoming product state.
 auto factor=bind_diagonal_slice(PhaseSliceLifting::apply(slice->slice), {10,11,12,13}).diagonal;check(factor.variables==std::vector<Integer>({10,11,12}));check(factor.entries.size()==8);
 std::vector<SessionOperation> raw;for(const auto& op:block)std::visit([&](const auto& value){raw.emplace_back(value);},op);
 for(unsigned input=0;input<8;++input){
  std::vector<SessionOperation> prepared;for(unsigned q=0;q<3;++q)if((input>>q)&1)prepared.emplace_back(Gate::x(q));prepared.insert(prepared.end(),raw.begin(),raw.end());
  auto expected=oracle(3,prepared);unsigned output=input^(((input&1)!=0)?2:0);
  auto z=factor.entries.at(input).complex();check(std::abs(C(real(z.real),real(z.imag))-expected[output])<2e-5);
  auto conjugated=bind_diagonal_slice(PhaseSliceLifting::apply(slice->slice), {10,11,12,13}, true).diagonal.entries.at(input).complex();check(std::abs(C(real(conjugated.real),real(conjugated.imag))-std::conj(expected[output]))<2e-5);
 }
 // Entanglement crosses the slice boundary; SWAP and a filter surround separate slices.
 std::vector<QuantumOperation> ops{Gate::h(0),Gate::cx(0,3),Gate::h(1),Gate::h(2)};
 ops.insert(ops.end(),block.begin(),block.end());ops.emplace_back(Gate::swap(1,3));ops.emplace_back(Gate::h(0));ops.emplace_back(QuantumFilter{Predicate::parity(3)});
 auto second=ops.size();for(unsigned i=0;i<4;++i)ops.emplace_back(PhasePolynomial{{{6,Real(i+1)/Real(32)}}});ops.emplace_back(Gate::h(2));
 auto circuit=QuantumCircuit(4).with_operations(ops);
 std::vector<SessionOperation> all;for(const auto& op:ops)std::visit([&](const auto& value){all.emplace_back(value);},op);
 auto expected=oracle(4,all);
 std::size_t optimized_factors=0,reference_factors=0;
 for(bool enabled:{false,true}) {
  auto p=on.with("0176",enabled);auto graph=FactorGraph::ket_open(circuit,p);
  if(enabled)optimized_factors=graph.factors().size();else reference_factors=graph.factors().size();
  RepresentationPolicy representation;representation.optimizations=p;
  auto contraction=FactorContraction(graph,representation);
  for(unsigned key=0;key<16;++key){auto z=contraction.with_observations(graph.observations({Predicate::subcube(15,key)})).contracted().result().complex();check(std::abs(C(real(z.real),real(z.imag))-expected[key])<2e-5);}
  for(unsigned bit=0;bit<2;++bit){double wanted=0;for(unsigned key=0;key<16;++key)if((key&1)==bit)wanted+=std::norm(expected[key]);auto born=FactorGraph::born(circuit,{Predicate::subcube(1,bit)},p);auto mass=FactorContraction(born,representation).contracted().result().complex();check(std::abs(real(mass.real)-wanted)<3e-5);check(std::abs(real(mass.imag))<3e-5);}
  // Explicit tensor-train initial state must not disable the local slice.
  auto tt=QuantumCircuit(TensorTrain::basis(4)).with_operations(ops);auto tt_graph=FactorGraph::ket_open(tt,p);auto z=FactorContraction(tt_graph,representation).with_observations(tt_graph.observations({Predicate::subcube(15,7)})).contracted().result().complex();check(std::abs(C(real(z.real),real(z.imag))-expected[7])<2e-5);
  // Explicit layer boundaries split candidate intervals while preserving the result.
  auto layered=circuit.with_layer_ends({6,second,ops.size()});auto lg=FactorGraph::ket_open(layered,p);auto lz=FactorContraction(lg,representation).with_observations(lg.observations({Predicate::subcube(15,7)})).contracted().result().complex();check(std::abs(C(real(lz.real),real(lz.imag))-expected[7])<2e-5);
 }
 check(optimized_factors<reference_factors);
 // A three-wire slice inside a 131-wire circuit never allocates 2^131 cells.
 std::vector<QuantumOperation> high;for(unsigned i=0;i<4;++i)high.emplace_back(PhasePolynomial{{{(Integer(1)<<130)|1,Real(0.125)}}});
 auto hs=PhaseSliceLowering::apply(high,131,on);check(bool(hs));check(std::get<PhaseSlicePayload>(hs->slice.payload()).support.size()==2);std::vector<Integer> wires(131);for(unsigned i=0;i<131;++i)wires[i]=i;check(bind_diagonal_slice(PhaseSliceLifting::apply(hs->slice), wires).diagonal.entries.size()==4);
 // Huge exact periods are reduced symbolically, never converted to a floating angle first.
 PhasePolynomial symbolic;symbolic.exact_angles[1]=SymbolicReal::pi()*SymbolicReal::rational(Rational(Integer(1)<<1024)+Rational(1)/2);
 std::vector<QuantumOperation> exact{symbolic,symbolic,symbolic,symbolic};
 for(bool constants:{false,true}){auto es=PhaseSliceLowering::apply(exact,1,on.with("0025",constants));check(bool(es));for(const auto& [key,value]:bind_diagonal_slice(PhaseSliceLifting::apply(es->slice), {0}).diagonal.entries){(void)key;auto z=value.complex();check(std::abs(C(real(z.real),real(z.imag))-C(1,0))<2e-5);}}
 // Sparse wide blocks are declined by the cost model, without changing their graph.
 PhasePolynomial sparse;for(unsigned i=0;i<16;++i)sparse.angles[Integer(1)<<i]=Real(0.125);check(!PhaseSliceLowering::apply(std::vector<QuantumOperation>{sparse},16,on));
#ifdef PHASE_SLICE_GPU
 ComputeExecutor::select(ComputeBackend::gpu);
 Factor incoming{{10},{{0,Complex{Real(0.3),Real(0.2)}},{1,Complex{Real(0.5),Real(-0.1)}}}};
 auto before=ComputeExecutor::statistics().dispatches;
 auto reduced=DenseContraction::apply({AdaptiveFactor(factor),AdaptiveFactor(incoming)},10,RepresentationPolicy{false,false,0,0});
 check(bool(reduced));check(ComputeExecutor::statistics().dispatches>before);
 for(unsigned key=0;key<4;++key){auto wanted=(factor.entries.at(key*2)*incoming.entries.at(0)+factor.entries.at(key*2+1)*incoming.entries.at(1)).complex();auto actual=reduced->at(key).complex();check(std::abs(C(real(actual.real-wanted.real),real(actual.imag-wanted.imag)))<2e-5);}
 std::cout<<"slice factor GPU dispatches="<<ComputeExecutor::statistics().dispatches-before<<"\n";
#endif
 std::cout<<"phase slice tests passed; factors "<<reference_factors<<" -> "<<optimized_factors<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
