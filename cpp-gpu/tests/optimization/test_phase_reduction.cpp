#include "../../src/contraction/individual/back/compensated/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
// These tests exercise the phase kernels. Survey rewrites (0182-0184) cancel H.H on
// idle wires, after which the kernels decline sparse boundaries by design.
// Pin them off so the kernels stay under test.
void check(bool b,std::source_location loc=std::source_location::current()){if(!b)throw std::runtime_error("phase reduction check failed at "+std::to_string(loc.line()));}
void near(Number a,Number b,std::source_location loc=std::source_location::current()){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(32768)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()),loc);}
int main(){try{
 Real large=1;for(int i=0;i<std::numeric_limits<Real>::digits10+2;++i)large*=10;
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0152",enabled);auto reducer=optimization::phase_reduction(policy);
  Complex sum{0,0},correction{0,0};reducer.accumulate(sum,correction,{large,-large});for(unsigned i=0;i<32;++i)reducer.accumulate(sum,correction,{1,-1});reducer.accumulate(sum,correction,{-large,large});
  if(enabled)near(Number(sum),Number(Complex{32,-32}));else check(sum.real>=0 && sum.real<=32);
  for(unsigned count:{0u,1u,3u,5u,17u}){
   std::vector<Complex> values(count,Complex{1,-2});reducer.reduce(values);if(count)near(Number(values[0]),Number(Complex{Real(count),Real(-2*int(count))}));
   std::vector<std::array<Complex,4>> lanes(count);for(auto& row:lanes)row={Complex{1,2},Complex{3,-1},Complex{7,0},Complex{99,99}};reducer.reduce(lanes,3);
   if(count){near(Number(lanes[0][1]),Number(Complex{Real(3*count),Real(-int(count))}));check(lanes[0][3]==Complex{99,99});}
  }
  auto c=QuantumCircuit(13);for(unsigned q=0;q<13;++q)c=c.appended(Gate::h(q));
  const Real angle=Number::decimal("0.125").real();for(unsigned i=0;i<32;++i)c=c.appended(PhasePolynomial{{{1,Real(angle/32)}}});for(unsigned q=0;q<13;++q)c=c.appended(Gate::h(q));
  auto plan=compile_slice_execution(c,0,true,policy);check(plan && plan->layer_count()==1);
  using std::cos;using std::sin;Number scale=1;auto h=Gate::h(0).matrix()[0];for(unsigned q=0;q<13;++q)scale=scale*Number(2)*h*h;
  const auto oracle=[&](unsigned k){return k==0?scale*Number(Real(cos(angle))):k==1?scale*Number(Complex{0,Real(sin(angle))}):Number(0);};
  for(unsigned k:{0u,1u,2u,8191u})near(plan->evaluate(k),oracle(k));
  std::vector<Integer> keys{0,1,2,8191,0,1};auto values=plan->evaluate_many(keys);for(unsigned i=0;i<keys.size();++i)near(values[i],oracle(keys[i].convert_to<unsigned>()));
 }
 std::cout<<"phase reduction: cancellation, odd/empty partials, inactive lanes, 13-qubit analytic oracle and duplicate query keys passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
