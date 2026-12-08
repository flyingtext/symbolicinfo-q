#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <map>
#include <memory>
namespace carrier::optimization {
// Synchronization belongs to the owner so family and design lookup are atomic together.
template<class Key,class Value>
class PhaseDesignCache final : public StageAction<Semantic::dynamics,Engine::representation> {
    std::map<Key,std::weak_ptr<const Value>> entries_;
public:
    void prune() {
        for(auto it=entries_.begin();it!=entries_.end();)
            if(it->second.expired())it=entries_.erase(it);else ++it;
    }
    std::size_t size() const {return entries_.size();}
    void clear() {entries_.clear();}
    template<class Build> std::shared_ptr<const Value> get(const Key& key,bool reuse,Build build) {
        if(!reuse)return build();
        if(auto it=entries_.find(key);it!=entries_.end())
            if(auto live=it->second.lock())return live;
        auto value=build();entries_[key]=value;return value;
    }
};
}
