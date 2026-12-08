#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <memory>
#include <mutex>
namespace carrier::optimization {
template<class Plan> class AmplitudeQueryCache final : public StageAction<Semantic::individual,Engine::contraction> {
 mutable std::mutex mutex_;mutable std::shared_ptr<Plan> cached_;
public:
 template<class Factory> std::shared_ptr<Plan> get(const Policy& policy,Factory&& create) const {
  if(!policy.enabled("0021"))return create();
  {std::lock_guard lock(mutex_);if(cached_)return cached_;}
  auto candidate=create();
  std::lock_guard lock(mutex_);if(!cached_)cached_=std::move(candidate);return cached_;
 }
};
}
