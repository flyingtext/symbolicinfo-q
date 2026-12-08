#include "../../src/representation/deferred/middle/nonlinear-phase-transport/command.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("nonlinear transport check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
Real angle(const PhasePolynomial& p,const Integer& key){Real result=0;auto sign=[&](Integer mask){mask&=key;bool odd=false;while(mask!=0){odd=!odd;mask&=mask-1;}return odd?-1:1;};for(const auto& [m,a]:p.angles)result+=sign(m)*a;for(const auto& [m,a]:p.exact_angles)result+=sign(m)*a.evaluate();return result;}
int main(){try{
 std::vector<std::size_t> inverse(8);std::vector<Number> matrix(64);
 for(unsigned x=0;x<8;++x){const unsigned y=x^((x&3)==3?4u:0u);inverse[y]=x;matrix[y*8+x]=1;}
 const Gate gate({0,1,2},matrix);const Integer targets=7;
 const PhasePolynomial phase{{{4,Number::decimal("0.17").real()}},{{5,SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/8)}}};
 for(bool enabled:{false,true}){
  const auto policy=optimization::Policy{}.with("0035",enabled);
  const auto transformed=optimization::nonlinear_phase(policy).execute({phase,gate,inverse,targets});check(bool(transformed)==enabled);
  for(unsigned input=0;input<8;++input){
   const unsigned output=input^((input&3)==3?4u:0u);
   if(transformed)near(Number(angle(*transformed,output)),Number(angle(phase,input)));
   CircuitCompileCheckpoint slice(QuantumCircuit(3,input).appended(phase).appended(gate),policy);while(!slice.complete())slice=slice.advance(1);
   check(slice.snapshot().operations().size()==2);
   check(std::holds_alternative<Gate>(slice.snapshot().operations()[0])==enabled);
   auto session=Carrier::quantum(3,input).with_optimizations(policy).session();session.walsh_phase(phase.angles);session.symbolic_walsh_phase(phase.exact_angles);session.gate(gate);auto state=session.compile();
   const Real a=angle(phase,input);const Number value(Complex{Real(cos(a)),Real(sin(a))});
   for(unsigned key=0;key<8;++key){near(AmplitudePlan(slice.snapshot(),policy).evaluate(key),key==output?value:Number(0));near(state.amplitude(key),key==output?value:Number(0));}
  }
  PhasePolynomial wide{{{(Integer(1)<<100)|4,Real(1)}}};auto moved=optimization::nonlinear_phase(policy).execute({wide,gate,inverse,targets});check(bool(moved)==enabled);
  if(moved)for(unsigned x=0;x<8;++x)for(bool spectator:{false,true}){Integer input=x,output=x^((x&3)==3?4u:0u);if(spectator){input|=Integer(1)<<100;output|=Integer(1)<<100;}near(Number(angle(*moved,output)),Number(angle(wide,input)));}
  for(unsigned count:{16u,17u}){PhasePolynomial many;for(unsigned i=0;i<count;++i)many.angles[Integer(i)*8+4]=Real(1);auto result=optimization::nonlinear_phase(policy).execute({many,gate,inverse,targets});check(bool(result)==(enabled&&count==16));if(result)check(result->angles.size()==64);}
 }

 std::vector<std::size_t> inverse4(16);std::vector<Number> matrix4(256);
 for(unsigned x=0;x<16;++x){unsigned y=x<2?1-x:x;inverse4[y]=x;matrix4[y*16+x]=1;}
 const Gate gate4({0,1,2,3},matrix4);const Integer targets4=15;
 for(unsigned count:{8u,9u}) {
  PhasePolynomial many;for(unsigned i=0;i<count;++i)many.angles[Integer(i)*16+1]=Real(1);
  auto result=optimization::nonlinear_phase(optimization::Policy{}).execute({many,gate4,inverse4,targets4});
  check(bool(result)==(count==8));if(result)check(result->angles.size()==64);
 }
 std::cout<<"nonlinear transport: Toffoli basis oracle, symbolic phases, OFF order, sessions, wide masks and term limits passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
