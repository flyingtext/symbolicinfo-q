#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <algorithm>
#include <deque>
#include <cstdlib>
#include <span>
namespace carrier::optimization {
class GpuInflightWindow final : public StageAction<Semantic::deferred,Engine::contraction> {
 std::size_t limit_,budget_,pending_=0,staging_=0;
public:
 static std::size_t configured_limit(const char* setting){
  if(setting){char* end=nullptr;const auto value=std::strtoull(setting,&end,10);
   if(end!=setting && !*end && value>=1 && value<=64)return static_cast<std::size_t>(value);
  }
  return 8;
 }
 GpuInflightWindow(const Policy& policy,std::size_t budget,std::size_t limit=8)
  :limit_(policy.enabled("0063")?std::clamp<std::size_t>(limit,1,64):1),budget_(budget){}
 std::size_t limit()const{return limit_;}
 std::size_t budget()const{return budget_;}
 template<class Wait>
 bool submitted(std::size_t bytes,bool last,ComputeStatistics& stats,Wait wait){
  ++pending_;staging_+=bytes;
  stats.sliced_pending_peak=std::max<std::uint64_t>(stats.sliced_pending_peak,pending_);
  if(!last && (pending_>=limit_ || staging_>=budget_)){
   wait();++stats.sliced_submission_waits;pending_=0;staging_=0;return true;
  }
  return false;
 }
 template<class Submit,class Collect,class Drain>
 static std::vector<std::vector<Complex>> execute(std::span<const ConditionedComputeGraph> graphs,std::size_t capacity,ComputeStatistics& stats,Submit submit,Collect collect,Drain drain){
  std::vector<std::vector<Complex>> results(graphs.size());
  std::deque<std::pair<std::size_t,std::size_t>> pending;
  std::size_t next=0;
  auto finish=[&]{auto [index,slot]=pending.front();results[index]=collect(slot);pending.pop_front();};
  try{
   for(std::size_t i=0;i<graphs.size();++i){
    const bool overlap=graphs[i].optimizations.enabled("0063");
    if(!overlap)while(!pending.empty())finish();
    if(pending.size()==capacity)finish();
    const auto slot=next++%capacity;
    submit(graphs[i],slot);pending.emplace_back(i,slot);
    stats.sliced_pending_peak=std::max<std::uint64_t>(stats.sliced_pending_peak,pending.size());
    if(!overlap)finish();
   }
   while(!pending.empty())finish();
  }catch(...){drain();throw;}
  return results;
 }
};
}
