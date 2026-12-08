#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"
#include "carrier/contraction/deferred/middle/compiled_iteration.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <iostream>
using namespace carrier;
void check(bool value){if(!value)throw std::runtime_error("symbolic fusion check failed");}
void near(Number a,Number b){const auto d=(a-b).complex();using std::abs;const Real tolerance=std::max(Real(1024)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real());check(abs(d.real)+abs(d.imag)<=tolerance);}
int main(){try{
 const auto h=Gate::h(0),z=Gate::z(0);
 const auto phase=Gate::phase(0,SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/4));
 for(bool identities:{true,false,true})for(bool enabled:{false,true}){
  const auto policy=optimization::Policy{}.with("0028",identities).with("0075",enabled);
  auto square=SymbolicGateMatrix::multiply(*h.symbolic_matrix(),*h.symbolic_matrix(),policy);
  check(bool(square)==enabled);
  if(square)check(square->numbers()==std::vector<Number>{1,0,0,1});
  auto phase_square=SymbolicGateMatrix::multiply(*phase.symbolic_matrix(),*phase.symbolic_matrix(),policy);
  check(bool(phase_square)==enabled);
  if(phase_square){auto values=phase_square->numbers();near(values[0],1);near(values[3],Number(Complex{0,1}));}
  auto compiled=CompiledIteration::compile({h,z},4,policy);check(bool(compiled));
  check(bool(compiled->gates().at(0).symbolic_matrix())==enabled);
  auto powered=compiled->power(3);check(bool(powered.gates().at(0).symbolic_matrix())==enabled);
  std::array<Number,2> expected{1,0};
  for(unsigned repetition=0;repetition<3;++repetition)for(const auto& gate:{h,z}){
   const auto& m=gate.matrix();expected={m[0]*expected[0]+m[1]*expected[1],m[2]*expected[0]+m[3]*expected[1]};
  }
  for(unsigned row=0;row<2;++row)near(powered.gates()[0].matrix()[row*2],expected[row]);
  CircuitCompileCheckpoint slice(QuantumCircuit(1).appended(h).appended(z),policy);while(!slice.complete())slice=slice.advance(1);
  check(slice.snapshot().operations().size()==1);
  check(bool(std::get<Gate>(slice.snapshot().operations()[0]).symbolic_matrix())==enabled);
  auto session=Carrier::quantum(1).with_optimizations(policy).session();
  for(unsigned i=0;i<3;++i){session.gate(h);session.gate(z);}
  const auto state=session.compile();check(state.optimizations()==policy);
  for(unsigned key=0;key<2;++key)near(state.amplitude(key),expected[key]);
  auto repeated=Carrier::quantum(1).with_optimizations(policy).session();
  repeated.repeat({h,z},3);
  check(repeated.pending().size()==1);
  check(bool(std::get<Gate>(repeated.pending()[0]).symbolic_matrix())==enabled);
  for(unsigned key=0;key<2;++key)near(repeated.amplitude(key),expected[key]);
  auto batch_owner=Carrier::quantum(1).with_optimizations(policy).session();
  auto batch=batch_owner.batch();batch.repeat({h,z},3);
  check(batch.pending().size()==1);
  check(bool(std::get<Gate>(batch.pending()[0]).symbolic_matrix())==enabled);
  const auto batch_state=batch.compile();
  for(unsigned key=0;key<2;++key)near(batch_state.amplitude(key),expected[key]);
  SymbolicGateMatrix empty,invalid;invalid.cells.resize(3);
  check(!SymbolicGateMatrix::multiply(empty,empty,policy));
  check(!SymbolicGateMatrix::multiply(invalid,invalid,policy));
 }
 std::cout<<"symbolic fusion: exact radicals/phases, numeric OFF, iteration and session oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
