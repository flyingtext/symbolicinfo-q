#include "contraction/deferred/back/ordered-gather/strategy.hpp"
namespace carrier {
std::vector<Factor> GroupedGatherPlan::execute(const FactorGraph& graph,const std::set<Integer>& retained,
    std::size_t max_axes,Stats* stats,optimization::Policy policy) {
    return optimization::ordered_gather(policy).execute({graph,retained,max_axes,stats,policy});
}
}
