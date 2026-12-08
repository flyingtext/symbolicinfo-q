#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <deque>
#include <functional>
namespace carrier::optimization {
template<class Storage> struct ConversionRequest {
    using Pointer=std::shared_ptr<const Storage>;
    Pointer source;
    const RepresentationPolicy& policy;
    std::function<std::pair<Pointer,std::size_t>()> compute;
};
template<class Storage> class ConversionQuery : public StageAction<Semantic::deferred,Engine::representation> {
public:
    virtual typename ConversionRequest<Storage>::Pointer execute(ConversionRequest<Storage>) const=0;
};
template<class Storage> class DirectConversion final : public ConversionQuery<Storage> {
public:
    typename ConversionRequest<Storage>::Pointer execute(ConversionRequest<Storage> request) const override {return request.compute().first;}
};
template<class Storage> class CachedConversion final : public ConversionQuery<Storage> {
    using Pointer=typename ConversionRequest<Storage>::Pointer;
    struct Trial {std::weak_ptr<const Storage> source;RepresentationPolicy policy;Pointer result;};
    mutable std::deque<Trial> trials_;
public:
    Pointer execute(ConversionRequest<Storage> request) const override {
        const auto& policy=request.policy;
        for(auto it=trials_.begin();it!=trials_.end();) {
            auto source=it->source.lock();if(!source){it=trials_.erase(it);continue;}
            if(source==request.source && it->policy==policy) return it->result;
            ++it;
        }
        auto [result,units]=request.compute();
        if(units<=policy.trial_work) {
            if(trials_.size()>=32)trials_.pop_front();
            trials_.push_back({request.source,policy,result});
        }
        return result;
    }
};
template<class Storage> typename ConversionRequest<Storage>::Pointer conversion_result(ConversionRequest<Storage> request) {
    // Matches the original per-thread ownership; no cross-worker cache lock.
    if(!request.policy.optimizations.enabled("0049"))return DirectConversion<Storage>{}.execute(std::move(request));
    thread_local CachedConversion<Storage> cached;
    return cached.execute(std::move(request));
}
}
