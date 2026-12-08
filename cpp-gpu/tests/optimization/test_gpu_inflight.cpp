#include "contraction/deferred/back/gpu-inflight-windows/strategy.hpp"
#include <stdexcept>
#include "contraction/deferred/back/gpu-demand/batch_tuner.hpp"
#include "contraction/deferred/back/gpu-demand/strategy.hpp"
#include "carrier/common/execution/gpu_memory_budget.hpp"
using namespace carrier;
static void check(bool value){if(!value)throw std::runtime_error("GPU submission window assertion failed");}
int main(){
 {
  using Tuner=optimization::GpuBatchTuner;
  check(Tuner::adaptive(nullptr) && Tuner::adaptive("adaptive") && !Tuner::adaptive("maximum"));
  bool invalid=false;try{Tuner::adaptive("bad");}catch(const std::invalid_argument&){invalid=true;}check(invalid);
  Tuner tuner(10,2);
  auto sample=[&](double seconds){auto n=tuner.batch();check(!tuner.observe(n,seconds));check(!tuner.observe(n,seconds));check(tuner.observe(n,seconds));};
  check(!tuner.observe(1,1) && !tuner.observe(2,0));
  sample(1);check(tuner.batch()==4 && tuner.probing());
  sample(1);check(tuner.batch()==8 && tuner.probing());
  sample(2);check(tuner.batch()==4 && !tuner.probing());
  Tuner capped(3,2);for(unsigned i=0;i<3;++i)capped.observe(2,1);
  check(capped.batch()==3);for(unsigned i=0;i<3;++i)capped.observe(3,1);
  check(capped.batch()==3 && !capped.probing());
  Tuner maximum(10,2,false);check(maximum.batch()==10 && !maximum.probing());
 }

 {
  check(GpuMemoryBudget::explicit_bytes("24576")==24ULL*1024*1024*1024);
  for(const auto* invalid:{"0","-1","24x","18446744073709551615"})check(GpuMemoryBudget::explicit_bytes(invalid)==0);
  optimization::GpuDemand banked({},100,100,8,1,false,1024,4500);
  check(banked.batch==45 && banked.banks()==5 && banked.bank_lanes()==10);
  std::uint64_t bytes=0;for(std::uint64_t i=0;i<banked.banks();++i){check(banked.bank_bytes(i)<=1024);bytes+=banked.bank_bytes(i);}
  check(bytes==banked.arena_bytes() && bytes==4500 && banked.bank_bytes(4)==500);
  optimization::GpuDemand small({},2,100,8,1,false,1024,4500);check(small.batch==2 && small.banks()==1 && small.arena_bytes()==200);
  optimization::GpuDemand off(optimization::Policy{}.with("0094",false),100,100,8,1,false,1024,4500);check(off.batch==10 && off.banks()==1);
  optimization::GpuDemand meta({},100,16,250,1,false,1024,8192);check(meta.batch==6);
 }

 {
  using Window=optimization::GpuInflightWindow;
  check(Window::configured_limit(nullptr)==8);
  check(Window::configured_limit("16")==16);
  for(const auto* invalid:{"0","65","-1","abc","8x",""})check(Window::configured_limit(invalid)==8);
  ComputeStatistics stats;unsigned waits=0;
  Window window(optimization::Policy{},1000);
  for(unsigned i=0;i<7;++i)check(!window.submitted(10,false,stats,[&]{++waits;}));
  check(window.submitted(10,false,stats,[&]{++waits;}));check(waits==1 && stats.sliced_pending_peak==8);
  Window bounded(optimization::Policy{},25,16);
  check(!bounded.submitted(20,false,stats,[&]{++waits;}));
  check(bounded.submitted(20,false,stats,[&]{++waits;}));check(waits==2);
 }
 for(bool enabled:{false,true}){
  ComputeStatistics stats;unsigned waits=0;
  optimization::GpuInflightWindow window(optimization::Policy{}.with("0063",enabled),1000,16);
  const unsigned limit=enabled?16:1;
  for(unsigned i=1;i<=limit;++i)check(window.submitted(1,false,stats,[&]{++waits;})==(i==limit));
  check(waits==1);
  check(!window.submitted(1000,true,stats,[&]{++waits;}));
 }
}
