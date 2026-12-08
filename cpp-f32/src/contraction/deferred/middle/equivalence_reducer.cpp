#include "carrier/contraction/deferred/middle/equivalence_reducer.hpp"
#include "contraction/deferred/middle/equivalence-affine-propagation/strategy.hpp"
namespace carrier {
std::vector<Factor> EquivalenceReducer::reduce(const std::vector<Factor>& source,const std::set<Integer>& retained, optimization::Policy policy) {
    if (!policy.enabled("0005")) return optimization::UnreducedEquivalence{}.execute({source,retained,policy});
    return optimization::EquivalencePropagation{}.execute({source,retained,policy});
}
}
