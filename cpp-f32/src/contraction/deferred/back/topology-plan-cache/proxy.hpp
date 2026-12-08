#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <functional>
#include <list>
#include <mutex>
#include <unordered_map>
namespace carrier::optimization {
struct TopologyRequest {
    const ContractionPlan::Scopes& source;
    const std::set<Integer>& retained;
    std::size_t limit;
    bool full;
    Policy policy;
    std::optional<std::size_t> fingerprint={};
    std::shared_ptr<const ContractionPlan::Scopes> owner={};
};
struct TopologyBuild { std::shared_ptr<const ContractionPlan> plan; std::size_t payload_bytes; };
using TopologyCompiler=std::function<TopologyBuild()>;
class TopologyQuery : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    virtual std::shared_ptr<const ContractionPlan> get(const TopologyRequest&,const TopologyCompiler&) const=0;
};
class DirectTopology final : public TopologyQuery {
public:
    std::shared_ptr<const ContractionPlan> get(const TopologyRequest&,const TopologyCompiler& compile) const override {
        return compile().plan;
    }
};
class CachedTopology final : public TopologyQuery {
    struct Entry {
        std::shared_ptr<const ContractionPlan::Scopes> source;
        std::set<Integer> retained;
        std::size_t limit,bytes,hash;
        bool full;
        Policy policy;
        std::shared_ptr<const ContractionPlan> plan;
    };
    using Entries=std::list<Entry>;
public:
    explicit CachedTopology(std::size_t budget):budget_(budget) {}
    std::shared_ptr<const ContractionPlan> get(const TopologyRequest& request,const TopologyCompiler& compile) const override {
        const auto& [source,retained,limit,full,policy,fingerprint,owner]=request;
        std::size_t hash=fingerprint?*fingerprint:ContractionPlan::Topology::fingerprint(source);
        auto combine=[&](std::size_t value){hash^=value+std::size_t(0x9e3779b9)+(hash<<6)+(hash>>2);};
        combine(limit);combine(full);
        combine(retained.size());for(const auto& variable:retained)combine(std::hash<Integer>{}(variable));
        // Hash collisions, including different policies, require exact equality.
        auto find=[&]() -> std::shared_ptr<const ContractionPlan> {
            const auto [first,last]=index_.equal_range(hash);
            for(auto item=first;item!=last;++item) {
                auto it=item->second;
                if(it->full==full && it->limit==limit && ((owner && it->source==owner) || *it->source==source) && it->retained==retained && it->policy==policy) {
                    auto plan=it->plan;entries_.splice(entries_.end(),entries_,it);return plan;
                }
            }
            return {};
        };
        {std::lock_guard lock(mutex_);if(auto hit=find())return hit;}
        // Compilation and ownership copies never hold the publication lock.
        auto result=compile();
        std::size_t bytes=sizeof(Entry)+sizeof(Integer)*retained.size()+result.payload_bytes;
        for(const auto& scope:source)bytes+=sizeof(scope)+scope.size()*sizeof(Integer);
        if(bytes<=budget_) {
            Entry candidate{owner?owner:std::make_shared<const ContractionPlan::Scopes>(source),retained,limit,bytes,hash,full,policy,result.plan};
            std::lock_guard lock(mutex_);
            if(auto published=find())return published;
            {
                while(!entries_.empty() && (bytes>budget_-used_ || entries_.size()>=256)) {
                    auto oldest=entries_.begin();
                    const auto [first,last]=index_.equal_range(oldest->hash);
                    for(auto item=first;item!=last;++item)if(item->second==oldest){index_.erase(item);break;}
                    used_-=oldest->bytes;entries_.erase(oldest);
                }
                entries_.push_back(std::move(candidate));
                try {index_.emplace(hash,std::prev(entries_.end()));}
                catch(...) {entries_.pop_back();throw;}
                used_+=bytes;
            }
        }
        return result.plan;
    }
private:
    const std::size_t budget_;
    mutable std::mutex mutex_;
    mutable Entries entries_;
    mutable std::unordered_multimap<std::size_t,Entries::iterator> index_;
    mutable std::size_t used_=0;
};
inline const TopologyQuery& topology_query(const Policy& policy,const CachedTopology& cached) {
    static const DirectTopology direct;
    return policy.enabled("0047")?static_cast<const TopologyQuery&>(cached):static_cast<const TopologyQuery&>(direct);
}

}
