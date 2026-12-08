#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
namespace carrier::optimization {
struct KeyBatchRequest {std::size_t preferred,keys,memory,operations;Integer footprint;bool gpu;};
using KeyBatchStrategy=Strategy<Semantic::individual,Engine::contraction,KeyBatchRequest,std::size_t>;
class BudgetedKeyBatch final : public KeyBatchStrategy {
public: std::size_t execute(KeyBatchRequest r) const override {
 const auto desired=std::max<std::size_t>(1,r.gpu?r.keys:r.preferred);
 const Integer footprint=r.gpu?Integer(std::max<std::size_t>(1,r.operations))*256:std::max(Integer(1),r.footprint);
 const Integer affordable=Integer(r.memory)/footprint;
 return affordable<Integer(desired)?(affordable>0?affordable.convert_to<std::size_t>():1):desired;
 }
};
class IndividualKeyBatch final : public KeyBatchStrategy {
public: std::size_t execute(KeyBatchRequest) const override{return 1;}
};
inline std::size_t key_batch_size(KeyBatchRequest request,const Policy& policy){static const BudgetedKeyBatch batch;static const IndividualKeyBatch individual;const KeyBatchStrategy& strategy=policy.enabled("0057")?static_cast<const KeyBatchStrategy&>(batch):individual;return strategy.execute(std::move(request));}
}
