#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <algorithm>
#include <list>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>
namespace carrier::optimization {
template<class Entry>
class LruStore : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    using Value=decltype(Entry::output);
    using Match=bool(*)(const Entry&,const void*);
    template<class Predicate> std::optional<Value> find(std::size_t hash,const Predicate& predicate) {
        return find_impl(hash,&predicate,[](const Entry& e,const void* p){return (*static_cast<const Predicate*>(p))(e);});
    }
    virtual std::size_t size() const=0;
    virtual std::size_t remove_oldest()=0;
    virtual void push(Entry)=0;
private:
    virtual std::optional<Value> find_impl(std::size_t,const void*,Match)=0;
};
template<class Entry>
class HashedLru final : public LruStore<Entry> {
    std::list<Entry> entries_;
    std::unordered_multimap<std::size_t,typename std::list<Entry>::iterator> index_;
    std::optional<typename LruStore<Entry>::Value> find_impl(std::size_t hash,const void* context,typename LruStore<Entry>::Match match) override {
        const auto [first,last]=index_.equal_range(hash);
        for(auto item=first;item!=last;++item)if(match(*item->second,context)) {
            auto output=item->second->output;entries_.splice(entries_.end(),entries_,item->second);return output;
        }
        return {};
    }
public:
    std::size_t size() const override{return entries_.size();}
    void push(Entry entry) override {
        const auto hash=entry.hash;entries_.push_back(std::move(entry));
        try{index_.emplace(hash,std::prev(entries_.end()));}catch(...){entries_.pop_back();throw;}
    }
    std::size_t remove_oldest() override {
        const auto oldest=entries_.begin();const auto cost=oldest->units;
        const auto [begin,end]=index_.equal_range(oldest->hash);
        for(auto item=begin;item!=end;++item)if(item->second==oldest){index_.erase(item);break;}
        entries_.erase(oldest);return cost;
    }
};
template<class Entry>
class LinearLru final : public LruStore<Entry> {
    std::vector<Entry> entries_;
    std::optional<typename LruStore<Entry>::Value> find_impl(std::size_t,const void* context,typename LruStore<Entry>::Match match) override {
        for(auto it=entries_.begin();it!=entries_.end();++it)if(match(*it,context)) {
            auto output=it->output;std::rotate(it,std::next(it),entries_.end());return output;
        }
        return {};
    }
public:
    std::size_t size() const override{return entries_.size();}
    void push(Entry entry) override{entries_.push_back(std::move(entry));}
    std::size_t remove_oldest() override{const auto cost=entries_.front().units;entries_.erase(entries_.begin());return cost;}
};
template<class Entry> std::unique_ptr<LruStore<Entry>> lru_store(bool hashed) {
    if(hashed)return std::make_unique<HashedLru<Entry>>();
    return std::make_unique<LinearLru<Entry>>();
}
template<class Policy,class Inputs,class Identity>
std::size_t result_hash(std::size_t step,const Policy& policy,const Inputs& inputs,Identity identity) {
    std::size_t hash=step;
    auto mix=[&](std::size_t value){hash^=value+std::size_t(0x9e3779b9)+(hash<<6)+(hash>>2);};
    mix(policy.walsh);mix(policy.dd);mix(policy.trial_work);mix(policy.minimum_entries);
    for(const auto& input:inputs)mix(std::hash<const void*>{}(identity(input)));
    return hash;
}
}
