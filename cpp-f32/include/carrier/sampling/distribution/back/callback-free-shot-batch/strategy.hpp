#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace carrier::optimization {
struct ShotBatchRequest {std::size_t workers;bool first,callback,table;};
using ShotBatchStrategy=Strategy<Semantic::distribution,Engine::sampling,ShotBatchRequest,std::size_t>;
class OrdinaryShotBatch final : public ShotBatchStrategy {
public: std::size_t execute(ShotBatchRequest r) const override {
    if(!r.workers)throw std::invalid_argument("shot batch requires a worker");
    return r.first && r.callback?1:r.workers;
}
};
class ExpandedShotBatch final : public ShotBatchStrategy {
public: std::size_t execute(ShotBatchRequest r) const override {
    const auto base=OrdinaryShotBatch{}.execute(r);
    // Preserve the existing table lane scheduling even when a callback is used.
    if(r.first && r.callback)return base;
    const std::size_t multiplier=r.table?32:r.callback?1:8;
    if(base>std::numeric_limits<std::size_t>::max()/multiplier)
        throw std::overflow_error("shot batch capacity overflow");
    return base*multiplier;
}
};
inline const ShotBatchStrategy& shot_batch(const Policy& policy) {
    static const ExpandedShotBatch expanded;static const OrdinaryShotBatch ordinary;
    return policy.enabled("0058")?static_cast<const ShotBatchStrategy&>(expanded):ordinary;
}
}
