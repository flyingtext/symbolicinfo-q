#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <array>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
namespace carrier::optimization {
class ConditionedDependencyMemo final : public StageAction<Semantic::distribution,Engine::contraction> {
 struct Shard {
  using Key=std::pair<std::size_t,Integer>;
  std::mutex mutex;std::map<Key,AdaptiveFactor> values;std::deque<Key> order;std::size_t units=0;
 };
 std::array<Shard,32> shards_;
public:
 std::optional<AdaptiveFactor> find(std::size_t id,const Integer& dependencies,const Integer& pattern) {
  auto& shard=shards_[id%shards_.size()];
  const Shard::Key key{id,Integer(pattern&dependencies)};
  std::lock_guard lock(shard.mutex);
  if(auto it=shard.values.find(key);it!=shard.values.end()) return it->second;
  return std::nullopt;
 }
 void store(std::size_t id,const Integer& dependencies,const Integer& pattern,const AdaptiveFactor& value) {
  const auto cost=value.units();
  auto& shard=shards_[id%shards_.size()];
  const Shard::Key key{id,Integer(pattern&dependencies)};
  if(cost<=4096){
   std::lock_guard lock(shard.mutex);
   if(!shard.values.contains(key)){
    while(!shard.order.empty() && (shard.values.size()>=128 || cost>4096-shard.units)){
     auto it=shard.values.find(shard.order.front());shard.units-=it->second.units();shard.values.erase(it);shard.order.pop_front();
    }
    shard.values.emplace(key,value);shard.order.push_back(key);shard.units+=cost;
   }
  }
 }
};
}
