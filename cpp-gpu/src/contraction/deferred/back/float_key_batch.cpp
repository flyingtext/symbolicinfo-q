#include "contraction/individual/back/soa/strategy.hpp"
namespace carrier {
std::optional<std::vector<Number>> ContractionPlan::floating_batch(const std::vector<std::vector<AdaptiveFactor>>& batches,std::size_t budget,FloatSession* session,FloatBatchStats* stats) {
    if(stats)*stats={};
    if(batches.size()>16)throw std::invalid_argument("float key batch exceeds sixteen lanes");
    if(batches.empty())return std::vector<Number>{};
    for(const auto& factor:batches.front())if(factor.variables().size()>16)return {};
    for(const auto& batch:batches) {
        if(batch.size()!=batches.front().size())return {};
        for(std::size_t i=0;i<batch.size();++i)if(batch[i].variables()!=batches.front()[i].variables())return {};
    }
    const auto policy=session?session->optimizations():optimization::Policy{};
    return optimization::batch_strategy(policy).execute({batches,budget,session,stats});
}
}
