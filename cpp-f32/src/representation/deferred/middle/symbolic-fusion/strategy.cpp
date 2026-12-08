#include "representation/deferred/middle/symbolic-fusion/strategy.hpp"
namespace carrier::optimization {
std::shared_ptr<const SymbolicGateMatrix> ExactSymbolicProduct::execute(SymbolicFusionRequest r) const {
const auto& a=r.after;const auto& b=r.before;const auto policy=r.policy;

    if(a.cells.size()!=b.cells.size() || a.cells.size()>256) return {};
    const auto dimension=Integer(sqrt(Integer(a.cells.size()))).convert_to<std::size_t>();
    if(dimension==0 || dimension*dimension!=a.cells.size()) return {};
    auto result=std::make_shared<SymbolicGateMatrix>();result->cells.resize(a.cells.size());
    try {
        for(std::size_t r=0;r<dimension;++r) for(std::size_t c=0;c<dimension;++c) for(std::size_t k=0;k<dimension;++k)
            result->cells[r*dimension+c]=SymbolicGateScalar::sum(std::move(result->cells[r*dimension+c]),SymbolicGateScalar::product(a.cells[r*dimension+k],b.cells[k*dimension+c],policy),policy);
    } catch(const std::length_error&) {return {};}
    return result;

}
}
