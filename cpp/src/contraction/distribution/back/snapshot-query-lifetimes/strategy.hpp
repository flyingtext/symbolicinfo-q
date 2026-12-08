#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <memory>
#include <atomic>
#include <mutex>
namespace carrier::optimization {
class SnapshotQuery final : public StageAction<Semantic::distribution,Engine::contraction> {
    bool reuse_;
public:
    explicit SnapshotQuery(const Policy& policy):reuse_(policy.enabled("0026")){}
    template<class T,class Build>
    std::shared_ptr<const T> checked(std::atomic<bool>& ready,std::shared_ptr<const T>& published,Build build) const {
        if(!reuse_)return build();
        if(!ready.load()) {
            auto candidate=build();std::shared_ptr<const T> expected;
            std::atomic_compare_exchange_strong(&published,&expected,std::move(candidate));
            ready.store(true);
        }
        return std::atomic_load(&published);
    }
    template<class T,class Build>
    std::shared_ptr<const T> once(std::once_flag& ready,std::shared_ptr<const T>& published,Build build) const {
        if(!reuse_)return build();
        std::call_once(ready,[&]{published=build();});
        return published;
    }
    template<class T,class Build>
    std::shared_ptr<const T> get(std::shared_ptr<const T>& published,Build build) const {
        if(!reuse_)return build();
        if(auto existing=std::atomic_load(&published))return existing;
        auto candidate=build();std::shared_ptr<const T> expected;
        if(std::atomic_compare_exchange_strong(&published,&expected,candidate))return candidate;
        return expected;
    }
};
class SnapshotExecution final : public StageAction<Semantic::deferred,Engine::contraction> {
    bool reuse_;
public:
    explicit SnapshotExecution(const Policy& policy):reuse_(policy.enabled("0026")){}
    template<class T> std::shared_ptr<T> memo(const std::shared_ptr<T>& retained) const {
        return reuse_?retained:std::make_shared<T>();
    }
};
}
