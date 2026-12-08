#include "../../src/representation/deferred/middle/parity-phase/command.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("parity phase check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 for(bool identities:{true,false,true})for(bool enabled:{false,true})for(bool closed:{false,true})for(unsigned count:{7u,8u,9u})for(unsigned basis=0;basis<4;++basis){
  const auto policy=optimization::Policy{}.with("0028",identities).with("0100",enabled);
  auto source=QuantumCircuit(2,basis).appended(Gate::cx(0,1));
  auto session=Carrier::quantum(2,basis).with_optimizations(policy).session();session.gate(Gate::cx(0,1));
  const unsigned transformed=basis^((basis&1)?2u:0u);Real angle=0;
  for(unsigned i=0;i<count;++i){
   const Real value=Number::decimal("0.01").real()*Real(i+1);const Integer mask=i%2?3:2;
   source=source.appended(PhasePolynomial{{{mask,value}}});session.walsh_phase({{mask,value}});
   const unsigned bits=transformed&mask.convert_to<unsigned>();const bool odd=((bits&1)!=0)^((bits&2)!=0);angle+=odd?-value:value;
  }
  if(closed){source=source.appended(Gate::cx(0,1));session.gate(Gate::cx(0,1));}
  auto compact=optimization::parity_phase(policy).execute({source});
  check(compact.operations().size()==(enabled&&closed&&count>=8?1u:source.operations().size()));
  if(!enabled)check(compact.operations()==source.operations());
  const auto state=session.compile();check(state.optimizations()==policy);
  const unsigned output=closed?basis:transformed;
  const Number expected(Complex{Real(cos(angle)),Real(sin(angle))});
  for(unsigned key=0;key<4;++key){const Number value=key==output?expected:Number(0);near(AmplitudePlan(compact,policy).evaluate(key),value);near(state.amplitude(key),value);}
 }
 // Semantic masks remain multiprecision beyond a machine word.
 auto wide=QuantumCircuit(104).appended(Gate::cx(100,102));
 for(unsigned i=0;i<8;++i)wide=wide.appended(PhasePolynomial{{{Integer(1)<<102,Real(1)}}});
 wide=wide.appended(Gate::cx(100,102));
 auto compact=optimization::parity_phase(optimization::Policy{}).execute({wide});
 check(compact.operations().size()==1);
 check(std::get<PhasePolynomial>(compact.operations()[0]).angles.at((Integer(1)<<100)|(Integer(1)<<102))==8);

 const auto exact=SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/16);
 auto symbolic=QuantumCircuit(2).appended(Gate::cx(0,1));
 for(unsigned i=0;i<8;++i)symbolic=symbolic.appended(PhasePolynomial{{},{{2,exact}}});
 symbolic=symbolic.appended(Gate::cx(0,1));
 auto barrier=QuantumCircuit(2).appended(Gate::cx(0,1));
 for(unsigned i=0;i<4;++i)barrier=barrier.appended(PhasePolynomial{{{2,Real(1)}}});
 barrier=barrier.appended(QuantumFilter{Predicate::subcube(1,0)});
 for(unsigned i=0;i<4;++i)barrier=barrier.appended(PhasePolynomial{{{2,Real(1)}}});
 barrier=barrier.appended(Gate::cx(0,1));
 for(bool identities:{true,false,true})for(bool enabled:{false,true}) {
  const auto policy=optimization::Policy{}.with("0028",identities).with("0100",enabled);
  const auto result=optimization::parity_phase(policy).execute({symbolic});
  check(result.operations().size()==(enabled?1u:10u));
  if(enabled)check(std::get<PhasePolynomial>(result.operations()[0]).exact_angles.at(3)==exact*SymbolicReal::rational(8));
  check(optimization::parity_phase(policy).execute({barrier}).operations()==barrier.operations());
 }
 std::cout<<"parity phase: ON/OFF, 7/8/9 threshold, open/closed frames, basis oracle, sessions and wide masks passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
