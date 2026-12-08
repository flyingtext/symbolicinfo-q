#include "../../src/representation/deferred/middle/fourier-cx/strategy.hpp"
#include "carrier/contraction/deferred/back/ket_lowering.hpp"
#include "../../src/contraction/individual/back/memory-aware-key-batch/strategy.hpp"
#include "../../src/contraction/deferred/middle/incremental-region-scopes/strategy.hpp"
#include "../../src/contraction/deferred/middle/parallel-region-compile/command.hpp"
#include <thread>
#include "../../src/contraction/deferred/back/boundary-route-cost/strategy.hpp"
#include "carrier/contraction/deferred/back/layer_plan.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("boundary cost mismatch");}
int main(){try{
 for(bool enabled:{false,true}) {
  std::vector<unsigned> visits(64);auto caller=std::this_thread::get_id();
  auto policy=optimization::Policy{}.with("0044",enabled);
  check(optimization::region_compile(policy).execute({visits.size(),[&](std::size_t i){++visits[i];if(!enabled)check(std::this_thread::get_id()==caller);}})==enabled);
  for(auto value:visits)check(value==1);
  bool failed=false;try{optimization::region_compile(policy).execute({8,[](std::size_t i){if(i==3)throw std::runtime_error("compile error");}});}catch(const std::runtime_error&){failed=true;}check(failed);
 }
 for(bool on:{false,true}) {
  auto& strategy=optimization::region_scopes(optimization::Policy{}.with("0043",on));
  optimization::RegionIncidence incidence{{0,1},{1,2},{2,2},{3,1}};
  strategy.replace(incidence,{0,1},{1,2},{0,2});
  if(on)check(incidence==optimization::RegionIncidence({{0,1},{2,2},{3,1}}));
  else check(incidence==optimization::RegionIncidence({{0,1},{1,2},{2,2},{3,1}}));
  check(strategy.rebuild_after_merge()==!on);
 }
 ContractionPlan::Scopes scopes{{0,1},{1,2},{2,3},{3,0}};
 auto on=optimization::Policy{}.with("0045",true),off=on.with("0045",false);
 auto a=optimization::boundary_route_score(scopes,on),b=optimization::boundary_route_score(scopes,off);
 check(std::get<0>(a)==std::get<0>(b));check(std::get<1>(a)>0 && std::get<2>(a)>0);check(std::get<1>(b)==0 && std::get<2>(b)==0);
 ContractionPlan::Scopes small{{0,1},{1,2}},large=small;for(unsigned i=0;i<8;++i)large.push_back({0,1});
 auto small_on=optimization::boundary_route_score(small,on),large_on=optimization::boundary_route_score(large,on);
 check(std::get<0>(small_on)==std::get<0>(large_on));check(small_on<large_on);
 check(optimization::boundary_route_score(small,off)==optimization::boundary_route_score(large,off));
 auto circuit=QuantumCircuit(4).appended(Gate::h(0)).appended(Gate::cx(0,1)).appended(Gate::cx(1,2)).appended(Gate::cx(2,3));
 auto graph=FactorGraph::ket_open(circuit);
 check(LayerPlan::score(graph,on)==optimization::boundary_route_score(graph,on));
 check(std::get<1>(LayerPlan::score(graph,off))==0);
 for(bool incremental:{false,true}) for(bool parallel:{false,true}) for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0043",incremental).with("0044",parallel).with("0045",enabled).with("0101",false).with("0015",false).with("0032",false).with("0034",false).with("0033",false);
  LayerPlan layers(graph,LayerPlan::unlimited_scope,false,policy);
  LayerPlan deferred(graph,LayerPlan::unlimited_scope,true,policy);
  check(layers.statistics().layers==deferred.statistics().layers);
  check(layers.statistics().merges>0);
  for(unsigned key=0;key<16;++key){
   auto expected=(key==0 || key==15)?Gate::h(0).matrix()[0]:Number(0);
   auto value=FactorContraction(layers.graph()).with_observations(layers.graph().observations({Predicate::subcube(15,key)})).contracted().result();
   auto delta=(value-expected).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<std::max(Real(8192)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));
  }
  AmplitudePlan plan(circuit,policy);
  auto h=Gate::h(0).matrix()[0];
  for(unsigned key=0;key<16;++key){auto expected=(key==0 || key==15)?h:Number(0);auto delta=(plan.evaluate(key)-expected).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<std::max(Real(8192)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
 }
 for(bool direct:{true,false,true}) for(bool prepared:{false,true}) for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0024",direct).with("0166",prepared).with("0057",enabled);
  check(optimization::key_batch_size({8,20,1024,2,Integer(256),false},policy)==(enabled?4:1));
  check(optimization::key_batch_size({8,20,4096,2,Integer(999999),true},policy)==(enabled?8:1));
  check(optimization::key_batch_size({8,20,0,2,Integer(256),false},policy)==1);
  check(optimization::key_batch_size({8,20,4096,std::numeric_limits<std::size_t>::max(),Integer(1),true},policy)==1);
  auto circuit=QuantumCircuit(20).appended(Gate::h(0)).appended(Gate::cx(0,1));
  policy=policy.with("0101",false).with("0015",false).with("0033",false).with("0034",false);
  AmplitudePlan plan(circuit,policy);std::vector<Integer> keys{3,0,1,3,8,0};auto values=plan.evaluate_many(keys);auto h=Gate::h(0).matrix()[0];
  for(unsigned i=0;i<keys.size();++i){auto expected=(keys[i]==0 || keys[i]==3)?h:Number(0);auto delta=(values[i]-expected).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<Real(8192)*std::numeric_limits<Real>::epsilon());}
 }
 for(bool direct:{true,false,true})for(bool share:{true,false,true})for(bool enabled:{false,true})for(bool reverse:{false,true}) {
  auto policy=optimization::Policy{}.with("0024",direct).with("0162",share).with("0081",enabled);
  auto circuit=QuantumCircuit(3).appended(Gate::h(reverse?2:0)).appended(Gate::cx(reverse?2:0,1)).appended(Gate::cx(1,reverse?0:2));
  auto h=Gate::h(0).matrix()[0];
  for(unsigned key=0;key<8;++key){std::size_t rewritten=99;auto graph=KetLowering::diagonalized(circuit,key,&rewritten,policy);check(rewritten==(enabled?2:0));auto result=FactorContraction(graph).contracted().result();auto expected=(key==0 || key==7)?h:Number(0);auto delta=(result-expected).complex();using std::abs;check(abs(delta.real)+abs(delta.imag)<Real(8192)*std::numeric_limits<Real>::epsilon());}
  const auto diagonal=circuit.appended(WalshDiagonal{{{1,Number(1)}}});
  for(unsigned key=0;key<8;++key) {
   auto graph=KetLowering::diagonalized(diagonal,key,nullptr,policy);
   auto result=FactorContraction(graph).contracted().result();
   const auto expected=key==0?h:key==7?-h:Number(0);
   const auto delta=(result-expected).complex();using std::abs;
   check(abs(delta.real)+abs(delta.imag)<Real(8192)*std::numeric_limits<Real>::epsilon());
  }
  check(!optimization::fourier_cx(policy).execute(Gate::swap(0,1)));
 }
 std::cout<<"boundary route cost: structural score and GHZ amplitudes ON/OFF passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
