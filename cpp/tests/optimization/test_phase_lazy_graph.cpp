#include "../../src/representation/deferred/middle/phase-lazy-graph/proxy.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase lazy graph check failed");}
int main(){try{
 auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 for(unsigned i=0;i<32;++i)circuit=circuit.appended(PhasePolynomial{{{1,Real(0.125)/32}}});for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0102",enabled);unsigned calls=0;
  auto source=optimization::phase_graph_source([&]{++calls;return FactorGraph::born_open(circuit,{});},policy);
  check(source->ready()==!enabled);check(calls==(enabled?0u:1u));auto first=source->get();check(source->ready() && calls==1);check(first==source->get() && calls==1);
  auto entangled=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::cx(0,1)).appended(Gate::y(2));
  ProbabilityContraction general(entangled,{},policy.with("0015",false));
  for(unsigned key=0;key<8;++key){using std::abs;Real expected=(key==4 || key==7)?Real(0.5):Real(0);check(abs(general.mass(Predicate::subcube(7,key))-expected)<std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
  ProbabilityContraction probability(circuit,{},policy);
  using std::sin;using std::cos;auto h=Gate::h(0).matrix()[0];Number scale=1;for(unsigned q=0;q<3;++q)scale=scale*Number(2)*h*h;
  for(unsigned key=0;key<8;++key){Real expected=(scale*scale).real()*(key==0?Real(cos(Real(0.125))*cos(Real(0.125))):key==1?Real(sin(Real(0.125))*sin(Real(0.125))):Real(0));using std::abs;check(abs(probability.mass(Predicate::subcube(7,key))-expected)<std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
 }
 unsigned attempts=0;optimization::DeferredPhaseGraph retry([&]{if(++attempts==1)throw std::runtime_error("retry");return FactorGraph::born_open(circuit,{});});bool failed=false;try{retry.get();}catch(const std::runtime_error&){failed=true;}check(failed && !retry.ready());check(bool(retry.get()) && attempts==2);
 std::cout<<"phase lazy graph: eager/deferred timing, shared result, retry and probability oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
