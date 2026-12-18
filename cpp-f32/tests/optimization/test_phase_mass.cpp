#include "carrier/contraction/distribution/back/phase_mass_plan.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include <iostream>
using namespace carrier;
// These tests exercise the phase kernels. Survey rewrites (0182-0184) cancel H.H on
// idle wires, after which the kernels decline sparse boundaries by design.
// Pin them off so the kernels stay under test.
void check(bool b){if(!b)throw std::runtime_error("phase mass check failed");}
void near(Real a,Real b){using std::abs;check(abs(a-b)<std::max(Real(8192)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 for(unsigned i=0;i<32;++i)circuit=circuit.appended(PhasePolynomial{{{3,Real(0.125)/32}}});for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 using std::sin;using std::cos;auto h=Gate::h(0).matrix()[0];Number scale=1;for(unsigned q=0;q<3;++q)scale=scale*Number(2)*h*h;
 auto weight=[&](unsigned key)->Real{return (scale*scale).real()*(key==0?Real(cos(Real(0.125))*cos(Real(0.125))):key==3?Real(sin(Real(0.125))*sin(Real(0.125))):Real(0));};

 // 0004 must also be captured by a cached phase mass plan.
 for(bool enabled:{true,false,true}) {
  const auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0004",enabled);
  for(bool conditioned:{false,true}) {
   std::vector<Predicate> conditions;
   if(conditioned) conditions.push_back(Predicate::modulo(4,3));
   auto tree=PhaseMassPlan::compile(circuit,conditions,policy);check(bool(tree));
   for(int modulus:{4,-4,3}) for(int remainder:{-1,0,3}) {
    auto event=Predicate::modulo(modulus,remainder);
    Real total=0;std::array<Real,2> split{};
    for(unsigned key=0;key<8;++key) {
     int r=int(key)%modulus;if(r && ((r<0)!=(modulus<0)))r+=modulus;
     if(r==remainder && (!conditioned || key%4==3)) {total+=weight(key);split[key&1]+=weight(key);}
    }
    near(tree->mass(event),total);
    auto actual=tree->split(event,0);near(actual[0],split[0]);near(actual[1],split[1]);
   }
  }
 }
 for(bool adaptive:{false,true})for(bool owner:{false,true})for(bool enabled:{false,true})for(bool conditioned:{false,true}){
  auto policy=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false).with("0099",adaptive).with("0103",enabled).with("0015",false).with("0168",owner);
  std::vector<Predicate> conditions;if(conditioned)conditions.push_back(Predicate::subcube(2,0));
  auto tree=PhaseMassPlan::compile(circuit,conditions,policy);check(bool(tree)==enabled);if(tree)check(tree->nodes()==15);
  ProbabilityContraction probability(circuit,conditions,policy);
  for(unsigned mask=0;mask<8;++mask)for(unsigned pattern=0;pattern<8;++pattern)if((pattern&mask)==pattern){
   auto event=Predicate::subcube(mask,pattern);Real expected=0;std::array<Real,2> split{};
   for(unsigned key=0;key<8;++key)if((key&mask)==pattern && (!conditioned || !(key&2))){expected+=weight(key);split[key&1]+=weight(key);}
   near(probability.mass(event),expected);if(tree){near(tree->mass(event),expected);auto result=tree->split(event,0);near(result[0],split[0]);near(result[1],split[1]);}
  }
  for(const auto& event:std::vector<Predicate>{Predicate::every(),Predicate::parity(1),Predicate::between(1,4),Predicate::modulo(3,0)}){
   Real expected=0;for(unsigned key=0;key<8;++key)if(event.matches(Integer(key)) && (!conditioned || !(key&2)))expected+=weight(key);
   near(probability.mass(event),expected);if(tree){near(tree->mass(event),expected);for(unsigned bit=0;bit<3;++bit){std::array<Real,2> expected_split{};for(unsigned key=0;key<8;++key)if(event.matches(Integer(key)) && (!conditioned || !(key&2)))expected_split[(key>>bit)&1]+=weight(key);auto split=tree->split(event,bit);near(split[0],expected_split[0]);near(split[1],expected_split[1]);}}
  }
  if(tree){near(tree->mass(Predicate::parity(0,true)),0);bool failed=false;try{tree->split(Predicate::every(),3);}catch(const std::out_of_range&){failed=true;}check(failed);}
 }
 check(!PhaseMassPlan::compile(QuantumCircuit(3),{}));
 std::cout<<"phase mass: ON tree/OFF general contraction, all subcubes, conditions and splits passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
