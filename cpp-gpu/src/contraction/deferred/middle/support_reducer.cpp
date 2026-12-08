#include "carrier/contraction/deferred/middle/support_reducer.hpp"
#include "contraction/deferred/middle/support-propagation/strategy.hpp"
namespace carrier {
std::vector<Factor> SupportReducer::reduce(const std::vector<Factor>& source, optimization::Policy policy) {
    if (!policy.enabled("0000")) return optimization::UnreducedSupport{}.execute({source,policy});
    return optimization::SupportPropagation{}.execute({source,policy});
}
}
