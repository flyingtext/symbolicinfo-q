#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <atomic>
#include <cstddef>
#include <utility>
namespace carrier::optimization {
class HybridTailSchedule final : public StageAction<Semantic::deferred,Engine::contraction> {
 const bool measured_;
 std::atomic<double> cpu_seconds_{0},gpu_seconds_{0};
public:
 explicit HybridTailSchedule(const Policy& policy):measured_(policy.enabled("0065")){}
 void cpu_timing(double seconds){if(measured_)cpu_seconds_.store(seconds,std::memory_order_relaxed);}
 void gpu_timing(std::size_t lanes,double seconds){if(measured_ && lanes)gpu_seconds_.store(seconds/lanes,std::memory_order_relaxed);}
 std::pair<std::size_t,std::size_t> take(std::atomic<std::size_t>& next,std::size_t end,bool first) const {
  auto begin=next.load(std::memory_order_relaxed);
  while(begin<end){
   if(measured_){
    const auto cpu=cpu_seconds_.load(std::memory_order_relaxed),gpu=gpu_seconds_.load(std::memory_order_relaxed);
    if(!first && gpu>0 && cpu>gpu*double(end-begin))return {end,end};
   }
   if(next.compare_exchange_weak(begin,begin+1,std::memory_order_relaxed))return {begin,begin+1};
  }
  return {end,end};
 }
};
}
