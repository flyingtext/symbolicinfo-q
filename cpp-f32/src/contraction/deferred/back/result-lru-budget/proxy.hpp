#include "contraction/deferred/back/budget/proxy.hpp"
#include "contraction/deferred/back/hash-lru/proxy.hpp"
#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include <list>
#include <mutex>
#include <unordered_map>
namespace carrier::optimization {
class ResultMemo final : public StageAction<Semantic::deferred,Engine::contraction> {
    struct Entry {
        std::size_t step;
        RepresentationPolicy policy;
        std::vector<AdaptiveFactor> inputs;
        AdaptiveFactor output;
        std::size_t units, hash;
    };
    mutable std::mutex mutex;
    std::optional<std::size_t> limit_;

    std::unique_ptr<LruStore<Entry>> store_;
    bool hashed_=true;
    std::size_t units=0;
    void select(bool hashed) {
        if(!store_ || hashed!=hashed_){auto next=lru_store<Entry>(hashed);store_=std::move(next);hashed_=hashed;units=0;}
    }
    static std::size_t key(std::size_t step,const RepresentationPolicy& policy,const std::vector<AdaptiveFactor>& inputs) {
        return result_hash(step,policy,inputs,[](const auto& input){return input.value_.get();});
    }
    static bool matches(const Entry& entry,std::size_t step,const RepresentationPolicy& policy,const std::vector<AdaptiveFactor>& inputs) {
        if(entry.step!=step || entry.inputs.size()!=inputs.size() || entry.policy.walsh!=policy.walsh || entry.policy.dd!=policy.dd ||
           entry.policy.trial_work!=policy.trial_work || entry.policy.minimum_entries!=policy.minimum_entries ||
           entry.policy.next_operation!=policy.next_operation || entry.policy.optimizations!=policy.optimizations)return false;
        for(std::size_t i=0;i<inputs.size();++i)if(entry.inputs[i].value_!=inputs[i].value_)return false;
        return true;
    }
public:
    explicit ResultMemo(std::optional<std::size_t> limit=std::nullopt):limit_(limit) {}
    std::size_t stored_units() const {std::lock_guard lock(mutex);return units;}
    std::size_t size() const {std::lock_guard lock(mutex);return store_?store_->size():0;}
    std::optional<AdaptiveFactor> find(std::size_t step,const RepresentationPolicy& policy,const std::vector<AdaptiveFactor>& inputs) {
        if(!policy.optimizations.enabled("0050"))return {};
        const bool hashed=policy.optimizations.enabled("0134");
        const auto hash=hashed?key(step,policy,inputs):0;
        std::lock_guard lock(mutex);select(hashed);
        return store_->find(hash,[&](const Entry& entry){return matches(entry,step,policy,inputs);});
    }

    void put(std::size_t step,const RepresentationPolicy& policy,std::vector<AdaptiveFactor> inputs,const AdaptiveFactor& output) {
        if(!policy.optimizations.enabled("0050"))return;
        static const BudgetOwners<std::size_t> owners;
        const auto budget=limit_?*limit_:owners.get(policy.optimizations.enabled("0099"),[&]{return std::make_unique<std::size_t>(std::max<std::size_t>(4096,WorkspaceBudget::automatic(policy.optimizations)/128/sizeof(Number)));});
        std::size_t cost=output.units();
        if(cost>=budget || inputs.size()>budget-cost-1)return;
        cost+=1+inputs.size();
        for(const auto& input:inputs){if(input.units()>budget-cost)return;cost+=input.units();}
        const bool hashed=policy.optimizations.enabled("0134");
        const auto hash=hashed?key(step,policy,inputs):0;
        std::lock_guard lock(mutex);select(hashed);
        if(store_->find(hash,[&](const Entry& entry){return matches(entry,step,policy,inputs);}))return;
        while(store_->size() && BudgetOwners<std::size_t>::exceeds(units,cost,budget))units-=store_->remove_oldest();
        store_->push({step,policy,std::move(inputs),output,cost,hash});
        units+=cost;
    }
};
}
