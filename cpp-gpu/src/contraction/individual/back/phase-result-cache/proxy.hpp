#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/numeric/number.hpp"
#include <functional>
#include <stdexcept>
#include <map>
#include <mutex>
#include <vector>
namespace carrier::optimization {
using PhaseProducer=std::function<std::vector<Number>(const std::vector<Integer>&)>;
class PhaseResultQuery : public StageAction<Semantic::individual,Engine::contraction> {
public:
    virtual std::vector<Number> evaluate(const std::vector<Integer>&,const PhaseProducer&) const=0;
};
class DirectPhaseResults final : public PhaseResultQuery {
public:
    std::vector<Number> evaluate(const std::vector<Integer>& keys,const PhaseProducer& produce) const override {
        return keys.empty()?std::vector<Number>{}:produce(keys);
    }
};
class CachedPhaseResults final : public PhaseResultQuery {
public:
    std::vector<Number> evaluate(const std::vector<Integer>& keys,const PhaseProducer& produce) const override {
        std::lock_guard lock(mutex_);
        std::map<Integer,std::size_t> missing;
        std::vector<Integer> requested;
        for(const auto& key:keys) if(!values_.contains(key) && missing.emplace(key,requested.size()).second)
            requested.push_back(key);
        const auto computed=requested.empty()?std::vector<Number>{}:produce(requested);
        if(computed.size()!=requested.size()) throw std::invalid_argument("phase producer returned wrong result count");
        std::vector<Number> result;result.reserve(keys.size());
        for(const auto& key:keys) {
            const auto found=values_.find(key);
            result.push_back(found!=values_.end()?found->second:computed[missing.at(key)]);
        }
        // Assemble before eviction: batches larger than capacity remain valid.
        constexpr std::size_t capacity=4096;
        for(std::size_t i=0;i<requested.size();++i) {
            if(values_.size()==capacity) values_.erase(values_.begin());
            values_.emplace(requested[i],computed[i]);
        }
        return result;
    }
private:
    mutable std::mutex mutex_;
    mutable std::map<Integer,Number> values_;
};
}
