#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
namespace carrier::optimization {
struct BatchRequest {
    const std::vector<std::vector<AdaptiveFactor>>& batches;
    std::size_t budget;
    ContractionPlan::FloatSession* session;
    ContractionPlan::FloatBatchStats* stats;
};
using BatchStrategy=Strategy<Semantic::individual,Engine::contraction,BatchRequest,std::optional<std::vector<Number>>>;
class SoaBatch final : public BatchStrategy {public: std::optional<std::vector<Number>> execute(BatchRequest) const override;};
class ScalarKeys final : public BatchStrategy {public: std::optional<std::vector<Number>> execute(BatchRequest) const override;};
inline const BatchStrategy& batch_strategy(const Policy& policy) {
    static const SoaBatch soa;static const ScalarKeys scalar;
    return policy.enabled("0079")?static_cast<const BatchStrategy&>(soa):scalar;
}
}
