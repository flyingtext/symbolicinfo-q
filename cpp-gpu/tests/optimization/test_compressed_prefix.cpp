#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("compressed prefix check failed");}
void near(Number a,Number b){using std::abs;auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 // The first control is open. Both branches have nonzero amplitude.
 auto mixed=QuantumCircuit(3,2).appended(Gate::h(0));
 for(int i=0;i<9;++i) mixed=mixed.appended(ControlledGate({0,1},Gate::x(2),Integer(2)));
 const auto compiled=mixed.compile();
 check(compiled.initial_state() && compiled.operations().empty());
 for(unsigned key=0;key<8;++key)
  near(compiled.initial_state()->amplitude(key),key==3 || key==6?Gate::h(0).matrix()[0]:Number(0));
 check(!mixed.compile(optimization::Policy{}.with("0033",false)).initial_state());
 for(bool share:{true,false,true})for(bool compressed:{false,true}) {
  const auto policy=optimization::Policy{}.with("0162",share).with("0033",compressed);
  auto source=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::cx(0,1)).appended(Gate::h(2));
  auto verify=[&](const QuantumCircuit& result){
   check(result.matrix_sharing()==share);
   for(const auto& op:result.operations())if(const auto* gate=std::get_if<Gate>(&op)){
    check(gate->matrix_sharing()==share);auto copy=*gate;check((&copy.matrix()==&gate->matrix())==share);
   }
   for(unsigned key=0;key<8;++key){
    const Number expected=(key&1)==((key>>1)&1)?Gate::h(0).matrix()[0]*Gate::h(2).matrix()[0]:Number(0);
    near(FactorContraction(FactorGraph::ket(result,key),RepresentationPolicy{.optimizations=policy}).contracted().result(),expected);
   }
  };
  verify(PrefixAbsorber::absorb(source,0,64,2048,nullptr,policy));
  verify(PrefixAbsorber::absorb(source,3,64,2048,nullptr,policy));
  verify(PrefixAbsorber::absorb_compressed(source,0,2048,262144,nullptr,policy));
  verify(PrefixAbsorber::absorb_compressed(source,2,2048,262144,nullptr,policy));
 }

 auto ghz=QuantumCircuit(8).appended(Gate::h(0));for(unsigned q=1;q<8;++q)ghz=ghz.appended(Gate::cx(q-1,q));
 const Number scale=Gate::h(0).matrix()[0];
 for(bool direct:{true,false,true})for(bool identities:{true,false,true}) {
  auto policy=optimization::Policy{}.with("0024",direct).with("0028",identities);
  PhasePolynomial phase;phase.angles.emplace(1,Real(0.25));
  WalshDiagonal diagonal;diagonal.coefficients.emplace(0,Number(Real(1)));diagonal.coefficients.emplace(1,Number(Real(1)));
  auto source=ghz.appended(phase).appended(diagonal);
  PrefixAbsorber::Report dense_report;
  auto result=PrefixAbsorber::absorb(source,8,64,2048,&dense_report,policy);
  check(result.initial_state() && result.operations().empty());check(dense_report.absorbed==10);
  using std::cos;using std::sin;
  auto expected=Number(Complex(2*scale.real()*cos(Real(0.25)),2*scale.real()*sin(Real(0.25))));
  for(unsigned key=0;key<256;++key)near(result.initial_state()->amplitude(key,policy),key==0?expected:Number(0));
 }

 for(bool memoized:{false,true})for(bool notifications:{false,true})for(bool enabled:{false,true})for(bool filter:{false,true}){
  const auto policy=optimization::Policy{}.with("0051",memoized).with("0033",enabled).with("0053",notifications);
  auto source=filter?ghz.appended(QuantumFilter{Predicate::subcube(1,0)}):ghz;
  PrefixAbsorber::Report report{99,99,99};auto result=PrefixAbsorber::absorb_compressed(source,64,2048,262144,&report,policy);
  check(bool(result.initial_state())==enabled);
  if(enabled){check(report.absorbed==8);check(report.candidates>0);check(report.state_entries>0);check(result.operations().size()==(filter?1u:0u));}
  else {check(report.absorbed==0 && report.candidates==0 && report.state_entries==0);check(result.operations()==source.operations());}
  for(unsigned key:{0u,1u,127u,255u}){Number expected=key==0 || (!filter&&key==255)?scale:Number(0);near(FactorContraction(FactorGraph::ket(result,key),RepresentationPolicy{.optimizations=policy}).contracted().result(),expected);}
  for(unsigned limit=0;limit<4;++limit){
   PrefixAbsorber::Report limited{99,99,99};
   auto unchanged=PrefixAbsorber::absorb_compressed(source,limit==0?0:64,limit==1?0:2048,limit==2?0:1,&limited,policy);
   check(unchanged.operations()==source.operations());check(!unchanged.initial_state());check(limited.absorbed==0);
  }
 }
 // Dense Walsh diagonal forces the DD butterfly above its parallel grain.
 auto diagonal_source=QuantumCircuit(10).appended(Gate::h(0));
 for(unsigned q=1;q<10;++q)diagonal_source=diagonal_source.appended(Gate::cx(q-1,q));
 WalshDiagonal diagonal;
 for(unsigned mask=0;mask<1024;++mask)diagonal.coefficients.emplace(mask,Number(Real(1)/Real(1024)));
 diagonal_source=diagonal_source.appended(diagonal);
 for(bool direct:{true,false,true})for(bool memoized:{false,true})for(bool notifications:{false,true})for(bool enabled:{false,true}) {
  const auto policy=optimization::Policy{}.with("0024",direct).with("0051",memoized).with("0033",enabled).with("0053",notifications);
  PrefixAbsorber::Report dense_report;
  const auto result=PrefixAbsorber::absorb_compressed(diagonal_source,64,4096,1048576,&dense_report,policy);
  if(enabled) {
   check(result.initial_state() && result.operations().empty());
   check(dense_report.absorbed==11);
   for(unsigned key=0;key<1024;++key)near(result.initial_state()->amplitude(key),key==0?scale:Number(0));
  } else {
   check(!result.initial_state() && result.operations()==diagonal_source.operations());
   check(dense_report.absorbed==0);
  }
 }
 auto wide=QuantumCircuit(64).appended(Gate::h(0));for(unsigned q=1;q<64;++q)wide=wide.appended(Gate::cx(q-1,q));
 PrefixAbsorber::Report report;auto compact=PrefixAbsorber::absorb_compressed(wide,64,2048,262144,&report);
 check(report.absorbed==64 && compact.initial_state() && compact.operations().empty());
 near(compact.initial_state()->amplitude(0),scale);near(compact.initial_state()->amplitude((Integer(1)<<64)-1),scale);check(compact.initial_state()->amplitude(1).is_zero());
 std::cout<<"compressed prefix: ON absorption/OFF preservation, filter checkpoint, budgets, independent GHZ oracle and 64-qubit state passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
