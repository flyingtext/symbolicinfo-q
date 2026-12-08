#include "carrier/contraction/individual/back/point_evaluator.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "../../src/contraction/deferred/back/worker-completion-notification/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/distribution/back/phase_mass_plan.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/dynamics/deferred/front/carrier_map_compilation.hpp"
#include <atomic>
#include <future>
#include <mutex>
#include <thread>
#include <iostream>
#include <cstdlib>
using namespace carrier;
void check(bool value){if(!value)throw std::runtime_error("cooperative owner check failed");}
int main(int argc,char**){try{
 if(argc>1){setenv("CARRIER_THREADS","invalid",1);unsigned count=0;
  Parallel::for_each(1,1,[&](std::size_t){++count;});
  Parallel::for_each_cooperative(32,1,[&](std::size_t){++count;},optimization::Policy{}.with("0168",false));
  check(count==33);return 0;
 }



 for(bool identities:{true,false,true}) {
  const auto policy=optimization::Policy{}.with("0028",identities);
  for(const Number& scale:std::vector<Number>{Real(0),Real(1),Complex{Real(0),Real(1)},Real(2)}) {
   const std::vector<Operation> operations{ValueTransform{Predicate::every(),scale,Number(Real(3))},ValueTransform{Predicate::every(),Number(Real(2)),Number(Real(1))}};
   const auto forward=PointEvaluator::forward(operations,7,Number(Real(5)),policy);
   const auto reverse=PointEvaluator::resolve(operations,7,policy);
   const auto expected=Number(Real(2))*(scale*Number(Real(5))+Number(Real(3)))+Number(Real(1));
   check(forward.first==7 && forward.second==expected);
   check(reverse.key==7 && reverse.scale*Number(Real(5))+reverse.offset==expected);
   auto map=CarrierMap(Layout::automatic()).with_optimizations(policy);
   map.set(7,Number(Real(5)));
   map.modulate(Predicate::every(),scale,Arithmetic::multiply).modulate(Predicate::every(),Number(Real(3)));
   map.modulate(Predicate::every(),Number(Real(2)),Arithmetic::multiply).modulate(Predicate::every(),Number(Real(1)));
   check(map.at(7)==expected && map.materialize().at(7)==expected);

  }
 }
 for(bool identities:{true,false,true}) {
  const auto policy=optimization::Policy{}.with("0028",identities);
  const std::vector<AdaptiveFactor> factors{
   AdaptiveFactor(Factor{{0},{{0,Number(Real(1))},{1,Number(Real(2))}}}),
   AdaptiveFactor(Factor{{0,1},{{0,Number(Real(3))},{1,Number(Real(4))},{2,Number(Real(5))},{3,Number(Real(6))}}})};
  ConditionalPlanCache cache(factors,{0,1},false,policy);
  for(unsigned repeat=0;repeat<2;++repeat) {
   check(cache.mass(0,0)==Number(28));
   const auto split=cache.split(0,0,0);check(split[0]==Number(8) && split[1]==Number(20));
   check(cache.mass(3,0)==Number(3));check(cache.mass(3,3)==Number(12));
  }
  ConditionalPlanCache projective(factors,{0,1},true,policy);
  const auto weights=projective.conditional_split(0,0,0);
  check(weights[0]*Number(5)==weights[1]*Number(2));
 }

 for(bool parallel:{true,false,true})for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0023",parallel).with("0168",enabled);const auto caller=std::this_thread::get_id();
  std::array<std::atomic<unsigned>,128> visits{};
  Parallel::for_each_cooperative(visits.size(),1,[&](std::size_t i){++visits[i];if(!enabled)check(std::this_thread::get_id()==caller);},policy);
  for(auto& count:visits)check(count.load()==1);
  bool failed=false;try{Parallel::for_each_cooperative(32,1,[](std::size_t i){if(i==7)throw std::runtime_error("worker failure");},policy);}catch(const std::runtime_error&){failed=true;}check(failed);
  std::mutex cache;std::unique_lock owner(cache);std::atomic<unsigned> waiting=0;
  const auto workers=Parallel::concurrency();
  auto blocked=std::async(std::launch::async,[&]{Parallel::for_each(workers,1,[&](std::size_t){++waiting;std::lock_guard lock(cache);});});
  while(waiting.load()!=workers)std::this_thread::yield();
  unsigned completed=0;
  // Every pool worker waits on this caller's cache lock: owner work must progress.
  Parallel::for_each_cooperative(64,1,[&](std::size_t){check(std::this_thread::get_id()==caller);++completed;},policy);
  check(completed==64);owner.unlock();blocked.get();
  std::atomic<unsigned> nested=0;
  Parallel::for_each(8,1,[&](std::size_t){Parallel::for_each_cooperative(16,1,[&](std::size_t){++nested;},policy);});check(nested==128);
 }
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0053",enabled);
  optimization::CompletionNotification completion(policy);
  struct Notification{unsigned count=0;void notify_all(){++count;}} notification;
  std::mutex mutex;std::size_t remaining=3;std::exception_ptr error;
  completion.finish(remaining,1,error,{},mutex,notification);check(remaining==2 && notification.count==(enabled?0u:1u));
  auto first=std::make_exception_ptr(std::runtime_error("first"));
  completion.finish(remaining,1,error,first,mutex,notification);
  completion.finish(remaining,1,error,std::make_exception_ptr(std::runtime_error("second")),mutex,notification);
  check(remaining==0 && error==first && notification.count==(enabled?1u:3u));
  for(bool cooperative:{false,true}){
   std::array<std::atomic<unsigned>,128> visits{};
   auto operation=[&](std::size_t i){++visits[i];};
   if(cooperative)Parallel::for_each_cooperative(128,1,operation,policy);else Parallel::for_each(128,1,operation,policy);
   for(auto& count:visits)check(count==1);
   bool failed=false;try{Parallel::for_each(64,1,[](std::size_t i){if(i==5)throw std::runtime_error("worker");},policy);}catch(const std::runtime_error&){failed=true;}check(failed);
   std::atomic<unsigned> nested=0;Parallel::for_each(8,1,[&](std::size_t){Parallel::for_each_cooperative(16,1,[&](std::size_t){++nested;},policy);},policy);check(nested==128);
  }
 }
 {
  struct Request{const int& value;optimization::Policy policy;};
  using Interface=optimization::Strategy<optimization::Semantic::deferred,optimization::Engine::contraction,Request,int>;
  struct Recorder final:Interface{int execute(Request r)const override{return r.policy.enabled("0053")?r.value:-r.value;}} recorder;
  auto policy=optimization::Policy{}.with("0053",false);
  optimization::PolicyBoundStrategy<Interface,Request,int> selected(recorder,policy);
  policy=policy.with("0053",true);int value=9;
  check(selected.execute({value,policy})==-9);value=17;check(selected.execute({value,policy})==-17);
 }
 {
  CarrierMap original(Layout::automatic());CarrierMap::Items entries;
  for(unsigned i=0;i<1024;++i)entries.emplace_back(i,Number(i+1));
  original.update(entries);original.flip(0);
  for(bool parallel:{true,false,true})for(bool enabled:{false,true}) {
   const auto policy=optimization::Policy{}.with("0023",parallel).with("0053",enabled);
   const auto selected=original.with_optimizations(policy);
   check(selected.optimizations()==policy);
   check(original.optimizations()==optimization::Policy{});
   for(const auto& [key,value]:selected.items())check(value==Number((key^1)+1));
   check(selected.compile().optimizations()==policy);
   check(selected.materialize().optimizations()==policy);
   check(selected.compilation().snapshot().optimizations()==policy);
   const Carrier owner({},selected);
   check(owner.optimizations()==policy && owner.representation().optimizations()==policy);
   auto session=owner.session();session.set(2000,7);
   const auto next=session.compile();check(next.optimizations()==policy && next.representation().optimizations()==policy);
   const auto switched=next.with_optimizations(policy.with("0053",!enabled));
   check(switched.representation().optimizations()==switched.optimizations());
   check(next.representation().optimizations()==policy);
   check(owner.contraction().sum(selected)==Number(524800));
  }
 }
 std::cout<<"cooperative owner: ON/OFF, saturated cache lock progress, nested groups, exceptions, exact coverage passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
