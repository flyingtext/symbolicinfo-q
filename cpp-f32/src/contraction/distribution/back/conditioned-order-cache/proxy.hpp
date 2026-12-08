#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <deque>
#include <functional>
#include <map>
#include <mutex>
namespace carrier::optimization {
using ConditionalOrderKey=std::pair<ContractionPlan::Scopes,std::set<Integer>>;
using ConditionalOrderPlan=std::shared_ptr<const ContractionPlan>;
using ConditionalOrderCompiler=std::function<ConditionalOrderPlan(const ConditionalOrderKey&)>;
class ConditionalOrderQuery : public StageAction<Semantic::distribution,Engine::contraction> {
public:
    virtual ConditionalOrderPlan get(ConditionalOrderKey key) const=0;
};
class DirectConditionalOrder final : public ConditionalOrderQuery {
public:
    explicit DirectConditionalOrder(ConditionalOrderCompiler compile):compile_(std::move(compile)) {}
    ConditionalOrderPlan get(ConditionalOrderKey key) const override { return compile_(key); }
private:
    ConditionalOrderCompiler compile_;
};
// Snapshot-owned proxy. Topology keys retain exact arbitrary-precision labels.
// This is the four-entry conditional cache (0007), distinct from the process
// topology cache (0047) inside the supplied compiler.
class CachedConditionalOrder final : public ConditionalOrderQuery {
public:
    explicit CachedConditionalOrder(ConditionalOrderCompiler compile):compile_(std::move(compile)) {}
    ConditionalOrderPlan get(ConditionalOrderKey key) const override {
        std::size_t scope_entries=0;
        for(const auto& scope:key.first) {
            if(scope.size()>16384-scope_entries) return compile_(key);
            scope_entries+=scope.size();
        }
        {std::lock_guard lock(mutex_);
         if(auto found=entries_.find(key);found!=entries_.end())return found->second;}
        // Compilation may run cooperative worker tasks; never hold the cache
        // lock while they can re-enter conditional contraction on this snapshot.
        auto plan=compile_(key);
        std::lock_guard lock(mutex_);
        if(auto found=entries_.find(key);found!=entries_.end())return found->second;
        if(entries_.size()==4) { entries_.erase(order_.front()); order_.pop_front(); }
        auto [inserted,unused]=entries_.emplace(key,plan);
        (void)unused;
        try { order_.push_back(std::move(key)); }
        catch(...) { entries_.erase(inserted); throw; }
        return plan;
    }
private:
    ConditionalOrderCompiler compile_;
    mutable std::mutex mutex_;
    mutable std::map<ConditionalOrderKey,ConditionalOrderPlan> entries_;
    mutable std::deque<ConditionalOrderKey> order_;
};
inline std::shared_ptr<const ConditionalOrderQuery> conditional_order_query(
    const Policy& policy,ConditionalOrderCompiler compile) {
    if(policy.enabled("0007")) return std::make_shared<CachedConditionalOrder>(std::move(compile));
    return std::make_shared<DirectConditionalOrder>(std::move(compile));
}
}
