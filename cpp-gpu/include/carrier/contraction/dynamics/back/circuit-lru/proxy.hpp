#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <list>
#include <optional>
#include <utility>
namespace carrier::optimization {
// The caller serializes access and consumes the reference before the next query.
// OFF owns only the current result; it never searches or populates the LRU.
template<class Entry>
class CircuitLru final : public StageAction<Semantic::dynamics,Engine::contraction> {
    const Policy policy_;
    std::list<Entry> entries_;
    std::optional<Entry> current_;
public:
    explicit CircuitLru(Policy policy={}):policy_(std::move(policy)) {}
    const Policy& policy() const {return policy_;}
    template<class Match,class Factory>
    std::pair<const Entry&,bool> get(Match match,Factory create) {
        if(!policy_.enabled("0148")) {
            current_.reset();
            current_.emplace(create());
            return {*current_,false};
        }
        auto found=std::find_if(entries_.begin(),entries_.end(),match);
        if(found!=entries_.end()) {
            entries_.splice(entries_.begin(),entries_,found);
            return {entries_.front(),true};
        }
        // Release the oldest compiled owner before allocating its replacement.
        if(entries_.size()>=4)entries_.pop_back();
        entries_.push_front(create());
        return {entries_.front(),false};
    }
};
}
