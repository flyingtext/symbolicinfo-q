#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <map>
#include <deque>
namespace carrier::optimization {
enum class GateCacheEviction {clear_all,fifo};
template<class Key,class Value,std::size_t Capacity,GateCacheEviction Eviction>
class LocalGateCache final : public StageAction<Semantic::deferred,Engine::representation> {
    static_assert(Capacity>0);
    std::map<Key,Value> values_;
    std::deque<Key> order_;
public:
    template<class Build> Value get(const Key& key,bool reuse,Build build) {
        if(!reuse)return build();
        if(auto it=values_.find(key);it!=values_.end())return it->second;
        Value value=build();
        if(values_.size()>=Capacity) {
            if constexpr(Eviction==GateCacheEviction::clear_all)values_.clear();
            else {values_.erase(order_.front());order_.pop_front();}
        }
        values_.emplace(key,value);
        if constexpr(Eviction==GateCacheEviction::fifo)order_.push_back(key);
        return value;
    }
};
template<class Value>
class LocalGateConstant final : public StageAction<Semantic::deferred,Engine::representation> {
public:
    template<class Build> static Value get(bool reuse,Build build) {
        if(!reuse)return build();
        static const Value value=build();
        return value;
    }
};

}
