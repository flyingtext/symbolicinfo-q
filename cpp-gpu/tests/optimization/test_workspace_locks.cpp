#include "carrier/common/execution/compute_backend.hpp"
#include "../../src/contraction/deferred/back/workspace-lock-partition/strategy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <future>
#include <barrier>
#include <iostream>
using namespace carrier;
void check(bool value){if(!value)throw std::runtime_error("workspace locks check failed");}
void near(Number value,Real expected){check(std::abs(value.complex().real-expected)<Real(0.0001) && std::abs(value.complex().imag)<Real(0.0001));}
std::vector<AdaptiveFactor> factors(unsigned i){return {AdaptiveFactor(Factor{{0},{{0,Number(Real(0.25)+Real(i)/64)},{1,Number(Real(0.75))}}}),AdaptiveFactor(Factor{{0},{{0,Number(Real(2))},{1,Number(Real(4))}}})};}
int main(){try{
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0054",enabled);optimization::WorkspaceLocks locks(policy);
  std::mutex scalar,batch;auto owner=locks.scalar(&scalar);
  std::promise<void> started;auto ready=started.get_future();
  auto task=std::async(std::launch::async,[&]{started.set_value();auto lock=locks.batch(&scalar,&batch);return lock.owns_lock();});
  ready.wait();
  if(enabled)check(task.wait_for(std::chrono::seconds(5))==std::future_status::ready);
  else check(task.wait_for(std::chrono::seconds(0))==std::future_status::timeout);
  owner.unlock();check(task.get());
  auto captured=locks.scalar(&scalar);locks.release_captured(captured);check(captured.owns_lock()==!enabled);
  check(!locks.scalar(nullptr).owns_lock());
 }
 for(auto backend:{ComputeBackend::cpu,ComputeBackend::webgpu}){ComputeExecutor::select(backend);
 for(bool enabled:{false,true})for(bool cooperative:{false,true}){
  ContractionPlan::FloatSession session(optimization::Policy{}.with("0054",enabled).with("0168",cooperative));
  std::barrier start(2);
  auto scalar=std::async(std::launch::async,[&]{for(unsigned i=0;i<32;++i){start.arrive_and_wait();auto value=ContractionPlan::floating_sum(factors(i),1,65536,nullptr,&session,nullptr,false);check(bool(value));near(*value,Real(3.5)+Real(i)/32);}});
  auto batch=std::async(std::launch::async,[&]{for(unsigned i=0;i<32;++i){start.arrive_and_wait();std::vector<std::vector<AdaptiveFactor>> inputs{factors(i),factors(i+1),factors(i+2)};auto values=ContractionPlan::floating_batch(inputs,65536,&session);check(values && values->size()==3);for(unsigned j=0;j<3;++j)near((*values)[j],Real(3.5)+Real(i+j)/32);}});
  scalar.get();batch.get();
 }
 }
 std::cout<<"workspace lock policy, captured lock lifetime and concurrent scalar/batch results passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
