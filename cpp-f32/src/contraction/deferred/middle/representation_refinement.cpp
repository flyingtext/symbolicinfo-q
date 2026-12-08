#include "representation/deferred/middle/refine-split/command.hpp"
#include "contraction/deferred/middle/refine-loop/command.hpp"
namespace carrier {
std::vector<AdaptiveFactor> AdaptiveFactor::decomposed(const RepresentationPolicy& policy) const {
    if(!policy.optimizations.enabled("0107"))return optimization::UnsplitFactor{}.execute(*this,policy);
    return optimization::ExactDecomposition{}.execute(*this,policy);
}
std::vector<AdaptiveFactor> ContractionPlan::refine(std::vector<AdaptiveFactor> factors,
    const std::set<Integer>& retained,const RepresentationPolicy& policy,std::size_t max_scope) {
    for(auto& factor:factors)factor=factor.with_optimizations(policy.optimizations);
    if(!policy.optimizations.enabled("0108"))return optimization::UnrefinedFactors{}.execute({std::move(factors),retained,policy,max_scope});
    return optimization::FixedPointRefinement{}.execute({std::move(factors),retained,policy,max_scope});
}
}
