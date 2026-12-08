#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <deque>
#include <functional>
#include <memory>
namespace carrier::optimization {
template<class Storage> struct NormalizationRequest {
    using Pointer=std::shared_ptr<const Storage>;
    Pointer source;
    std::size_t source_units;
    Policy policy;
    std::function<std::pair<Pointer,std::size_t>()> compute;
};
template<class Storage> class NormalizationQuery : public StageAction<Semantic::deferred,Engine::representation> {
public:
    virtual typename NormalizationRequest<Storage>::Pointer execute(NormalizationRequest<Storage>) const=0;
};
template<class Storage> class DirectNormalization final : public NormalizationQuery<Storage> {
public:
    typename NormalizationRequest<Storage>::Pointer execute(NormalizationRequest<Storage> request) const override {return request.compute().first;}
};
template<class Storage> class CachedNormalization final : public NormalizationQuery<Storage> {
    using Pointer=typename NormalizationRequest<Storage>::Pointer;
    struct Entry {Pointer input,output;std::size_t units;Policy policy;};
    mutable std::deque<Entry> entries_;
    mutable std::size_t used_=0;
public:
    Pointer execute(NormalizationRequest<Storage> request) const override {
        for(const auto& entry:entries_)if(entry.input==request.source && entry.policy==request.policy)return entry.output;
        auto [result,units]=request.compute();
        if(units<=4096 && request.source_units<=4096-units) {
            const auto cost=request.source_units+units;
            while(!entries_.empty() && (entries_.size()>=64 || cost>16384-used_)) {used_-=entries_.front().units;entries_.pop_front();}
            entries_.push_back({request.source,result,cost,request.policy});used_+=cost;
        }
        return result;
    }
};
template<class Storage> typename NormalizationRequest<Storage>::Pointer normalization_result(NormalizationRequest<Storage> request) {
    if(!request.policy.enabled("0164"))return DirectNormalization<Storage>{}.execute(std::move(request));
    thread_local CachedNormalization<Storage> cache;
    return cache.execute(std::move(request));
}
}
