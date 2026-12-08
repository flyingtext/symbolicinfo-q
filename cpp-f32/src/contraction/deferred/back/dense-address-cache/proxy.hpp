#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include <deque>
#include <functional>
#include <mutex>
namespace carrier::optimization {
struct AddressRequest {
    DenseKernel::Scopes scopes;
    Integer eliminated;
    std::size_t max_axes;
    Policy policy;
    std::function<std::shared_ptr<const DenseKernel>()> compute;
};
using AddressQuery=Strategy<Semantic::deferred,Engine::contraction,AddressRequest,std::shared_ptr<const DenseKernel>>;
class DirectAddressPlan final : public AddressQuery {
public: std::shared_ptr<const DenseKernel> execute(AddressRequest request) const override {return request.compute();}
};
class CachedAddressPlan final : public AddressQuery {
    struct Entry {DenseKernel::Scopes scopes;Integer eliminated;std::size_t max_axes;Policy policy;std::shared_ptr<const DenseKernel> kernel;};
    mutable std::mutex mutex_;
    mutable std::deque<Entry> entries_;
    mutable std::size_t used_=0;
public:
    std::shared_ptr<const DenseKernel> execute(AddressRequest request) const override {
        auto matches=[&](const Entry& e){return e.scopes==request.scopes && e.eliminated==request.eliminated && e.max_axes==request.max_axes && e.policy==request.policy;};
        {std::lock_guard lock(mutex_);for(const auto& e:entries_)if(matches(e))return e.kernel;}
        auto result=request.compute();if(!result)return {};
        const auto units=result->units();constexpr std::size_t budget=1<<20;
        if(units>budget)return result;
        std::lock_guard lock(mutex_);
        for(const auto& e:entries_)if(matches(e))return e.kernel;
        while(!entries_.empty() && (entries_.size()>=64 || units>budget-used_)) {used_-=entries_.front().kernel->units();entries_.pop_front();}
        entries_.push_back({std::move(request.scopes),std::move(request.eliminated),request.max_axes,request.policy,result});used_+=units;
        return result;
    }
};
inline std::shared_ptr<const DenseKernel> address_plan(AddressRequest request) {
    if(!request.policy.enabled("0155"))return DirectAddressPlan{}.execute(std::move(request));
    static CachedAddressPlan cache;return cache.execute(std::move(request));
}
}
