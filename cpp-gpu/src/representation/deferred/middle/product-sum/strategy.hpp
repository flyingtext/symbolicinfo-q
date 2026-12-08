#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"
namespace carrier::optimization {
struct ProductMergeRequest {ProductStateSum& result;std::vector<ProductStateSum::Term> terms;std::size_t max_terms;};
using ProductMergeStrategy=Strategy<Semantic::deferred,Engine::representation,ProductMergeRequest,bool>;
class MergeProportionalProducts final:public ProductMergeStrategy {public:bool execute(ProductMergeRequest) const override;};
class MergeIdenticalProducts final:public ProductMergeStrategy {public:bool execute(ProductMergeRequest) const override;};
inline const ProductMergeStrategy& product_merger(const Policy& p){
 static const MergeProportionalProducts proportional;static const MergeIdenticalProducts identical;
 return p.enabled("0016")?static_cast<const ProductMergeStrategy&>(proportional):identical;
}
}
