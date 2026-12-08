#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase trace policy check failed");}
void near(Real a,Real b){using std::abs;check(abs(a-b)<std::max(Real(8192)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 PhasePolynomial phase{{{3,Real(0.2)},{0,Real(0.03125)}}};phase.exact_angles[4]=SymbolicReal::rational(Rational(1)/8);
 circuit=circuit.appended(phase);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 using std::sin;using std::cos;auto h=Gate::h(0).matrix()[0];Number scale=1;for(unsigned q=0;q<3;++q)scale=scale*Number(2)*h*h;
 auto weight=[&](unsigned key)->Real{if((key&1)!=((key>>1)&1))return 0;auto a=(key&1)?Real(sin(Real(0.2))):Real(cos(Real(0.2)));auto b=(key&4)?Real(sin(Real(0.125))):Real(cos(Real(0.125)));return (scale*scale).real()*a*a*b*b;};
 for(bool direct:{true,false,true})for(bool reuse:{true,false,true})for(bool share:{true,false,true})for(bool enabled:{false,true}){
  auto plan=PhaseTracePlan::compile(circuit,optimization::Policy{}.with("0024",direct).with("0011",reuse).with("0162",share).with("0105",enabled));check(bool(plan));
  check(enabled?plan->graph(0).factors().size()==3:plan->graph(0).factors().size()>3);
  for(unsigned mask=0;mask<8;++mask)for(unsigned pattern=0;pattern<8;++pattern)if((mask&pattern)==pattern){
   Real expected=0;for(unsigned key=0;key<8;++key)if((key&mask)==pattern)expected+=weight(key);near(plan->mass(mask,pattern),expected);
   for(unsigned bit=0;bit<3;++bit){std::array<Real,2> expected_split{};for(unsigned key=0;key<8;++key)if((key&mask)==pattern)expected_split[(key>>bit)&1]+=weight(key);auto result=plan->split(mask,pattern,bit);near(result[0],expected_split[0]);near(result[1],expected_split[1]);}
  }
  bool failed=false;try{plan->graph(8);}catch(const std::out_of_range&){failed=true;}check(failed);
 }
 std::cout<<"phase trace: reduced/full Born graph, canceled spectator/global phases and all subcube splits passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
