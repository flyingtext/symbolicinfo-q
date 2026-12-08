#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("compile search check failed");}
void near(Number a,Number b){using std::abs;const auto d=(a-b).complex();check(abs(d.real)+abs(d.imag)<=std::max(Real(8192)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 // Non-Clifford rotations keep this fixture on the bounded prefix-search route.
 const auto rotation=GateLibrary::make("ry",{0},{Number::decimal("0.173").real()});
 const std::vector<Gate> block{rotation,Gate::cx(0,1),Gate::h(1),Gate::cx(1,2),rotation,Gate::cx(0,2),Gate::h(2),Gate::cx(2,1)};
 for(unsigned repeat:{1u,4u}) {
  QuantumCircuit raw(3);std::array<Number,8> expected{};expected[0]=1;
  for(unsigned i=0;i<repeat;++i)for(const auto& g:block){
   raw=raw.appended(g);std::array<Number,8> next{};
   const auto& targets=g.targets();const auto& m=g.matrix();unsigned dim=1u<<targets.size();
   for(unsigned input=0;input<8;++input){
    unsigned base=input,column=0;
    for(unsigned p=0;p<targets.size();++p){auto q=targets[p].convert_to<unsigned>();column|=((input>>q)&1)<<p;base&=~(1u<<q);}
    for(unsigned row=0;row<dim;++row){unsigned output=base;for(unsigned p=0;p<targets.size();++p)output|=((row>>p)&1)<<targets[p].convert_to<unsigned>();next[output]=next[output]+m[row*dim+column]*expected[input];}
   }
   expected=std::move(next);
  }
  for(bool enabled:{false,true}) {
   const auto policy=optimization::Policy{}.with("0022",enabled);
   CircuitCompiler::SearchReport report{99,99,99};
   const auto result=CircuitCompiler::search(raw,4,2,10,2048,&report,policy);
   if(enabled && repeat==1){check(report.rounds>=2);check(report.absorbed>=4);check(report.candidates>0);}
   if(!enabled)check(report.rounds==0 && report.candidates==0 && report.absorbed==0);
   const auto zero=CircuitCompiler::search(raw,0,2,10,2048,&report,policy);
   check(report.rounds==0 && report.candidates==0 && report.absorbed==0);
   const auto bounded=CircuitCompiler::search(raw,4,2,1,1,&report,policy);check(report.absorbed==0);
   auto session=Carrier::quantum(3).with_optimizations(policy).session();
   for(unsigned i=0;i<repeat;++i)for(const auto& g:block)session.gate(g);
   const auto snapshot=session.compile();check(snapshot.optimizations()==policy);
   for(unsigned key=0;key<8;++key){near(AmplitudePlan(result,policy).evaluate(key),expected[key]);near(AmplitudePlan(zero,policy).evaluate(key),expected[key]);near(AmplitudePlan(bounded,policy).evaluate(key),expected[key]);near(snapshot.amplitude(key),expected[key]);}
  }
 }
 std::cout<<"compile search ON/OFF: reports, work bounds, independent gate oracle and Carrier session passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
