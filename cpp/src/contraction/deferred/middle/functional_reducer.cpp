#include "carrier/contraction/deferred/middle/functional_reducer.hpp"
#include "contraction/deferred/middle/functional-constraint-propagation/strategy.hpp"
namespace carrier {
std::vector<Factor> FunctionalReducer::reduce(std::vector<Factor> factors,const std::set<Integer>& retained, optimization::Policy policy) {
    if (!policy.enabled("0027")) return optimization::UnreducedFunctional{}.execute({std::move(factors),retained,policy});
    return optimization::FunctionalPropagation{}.execute({std::move(factors),retained,policy});
}
}
