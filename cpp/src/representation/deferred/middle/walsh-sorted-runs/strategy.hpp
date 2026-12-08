#pragma once
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <map>
#include <vector>
namespace carrier::optimization {
using WalshTerms=std::vector<std::pair<Integer,const Number*>>;
struct SparseProductRequest {const WalshTerms& left;const WalshTerms& right;std::size_t* sorted_runs=nullptr;Policy policy{};};
using SparseProductStrategy=Strategy<Semantic::deferred,Engine::representation,SparseProductRequest,std::map<Integer,Number>>;
class SortedRuns final : public SparseProductStrategy {public: std::map<Integer,Number> execute(SparseProductRequest) const override;};
class OrderedMapProducts final : public SparseProductStrategy {public: std::map<Integer,Number> execute(SparseProductRequest) const override;};
inline PolicyBoundStrategy<SparseProductStrategy,SparseProductRequest,std::map<Integer,Number>> sparse_product(const Policy& policy) {
    static const SortedRuns sorted;static const OrderedMapProducts reference;
    return {policy.enabled("0052")?static_cast<const SparseProductStrategy&>(sorted):reference,policy};
}
}
