#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/execution/progress.hpp"
#include <atomic>
#include <mutex>
#include <type_traits>
namespace carrier::optimization {
class GpuTopologyPreparation final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 template<class Backend> Backend read(const std::atomic<Backend>& mode) const{return mode.load(std::memory_order_relaxed);}
 template<class Backend,class Mutex> Backend selected(const std::atomic<Backend>& mode,Mutex& mutex,const Policy& policy) const{
  if(policy.enabled("0064"))return read(mode);
  std::lock_guard lock(mutex);return read(mode);
 }
 template<class Graphs,class Mutex,class Prepare,class Submit>
 decltype(auto) execute(const Graphs& graphs,Mutex& mutex,Prepare prepare,Submit submit) const{
  for(const auto& graph:graphs)if(graph.optimizations.enabled("0064"))prepare(graph);
  auto lock=ProgressScope::run("gpu.sliced.service_lock",[&]{return std::unique_lock(mutex);});
  for(const auto& graph:graphs)if(!graph.optimizations.enabled("0064"))prepare(graph);
  if constexpr(std::is_invocable_v<Submit,decltype(lock)&>)return submit(lock);
  else return submit();
 }
};
}
