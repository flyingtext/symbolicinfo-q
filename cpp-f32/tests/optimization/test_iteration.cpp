#include "../../src/contraction/deferred/middle/iteration-depth-compilation/strategy.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("iteration policy check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(2048)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 const std::vector<Gate> block{Gate::h(0),Gate::z(0)};
 std::array<Number,2> expected{1,0};
 for(unsigned repeat=0;repeat<3;++repeat)for(const auto& g:block){auto m=g.matrix();expected={m[0]*expected[0]+m[1]*expected[1],m[2]*expected[0]+m[3]*expected[1]};}
 for(bool share:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true})for(bool symbolic:{false,true}){
  const auto policy=optimization::Policy{}.with("0162",share).with("0013",enabled).with("0075",symbolic);
  auto diagonal=CompiledIteration::compile({Gate::phase(0,SymbolicReal::pi()*SymbolicReal::rational(Rational(1,4)))},4,policy);
  check(bool(diagonal));const auto diagonal_power=diagonal->power(3);for(const auto& gate:diagonal_power.gates())check(gate.matrix_sharing()==share);
  auto kernel=CompiledIteration::compile(block,4,policy);check(bool(kernel));
  auto powered=kernel->power(3);
  for(const auto& gate:powered.gates()){check(gate.matrix_sharing()==share);auto copy=gate;check((&copy.matrix()==&gate.matrix())==share);}check(powered.gates().size()==(enabled?1u:6u));
  if(!enabled)for(unsigned i=0;i<6;++i)check(powered.gates()[i]==block[i%2]);
  check(kernel->power(0).gates().empty());
  bool rejected=false;try{kernel->power(-1);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
  auto session=Carrier::quantum(1).with_optimizations(policy).session();session.repeat(block,3);
  check(session.pending().size()==(enabled?1u:6u));auto state=session.compile();
  for(unsigned key=0;key<2;++key)near(state.amplitude(key),expected[key]);
  auto owner=Carrier::quantum(1).with_optimizations(policy).session();auto batch=owner.batch();batch.repeat(block,3);
  check(batch.pending().size()==(enabled?1u:6u));auto batched=batch.compile();
  for(unsigned key=0;key<2;++key)near(batched.amplitude(key),expected[key]);
  const Gate x({0},{0,1,1,0});
  for(unsigned count:{3u,4u,5u}) {
   std::vector<QuantumOperation> operations(count,x);
   auto compact=optimization::iteration(policy).compact(operations,policy);
   for(const auto& op:compact)if(const auto* gate=std::get_if<Gate>(&op))check(gate->matrix_sharing()==share);
   check(compact.size()==(enabled&&count>=4?1u:count));
   if(!enabled)check(compact==operations);
  }
  std::vector<QuantumOperation> barrier{block[0],block[1],QuantumFilter{Predicate::subcube(1,0)},block[0],block[1]};
  check(optimization::iteration(policy).compact(barrier,policy)==barrier);
  auto empty=CompiledIteration::compile({},4,policy);check(bool(empty));check(empty->power(Integer(1)<<150).gates().empty());
 }
 std::cout<<"iteration ON/OFF: noncommuting block order, session/batch, search threshold and barriers passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
