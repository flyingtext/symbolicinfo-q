#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <functional>
#include <tuple>
namespace carrier::optimization {
struct OrderSearchRequest {
    const ContractionPlan::Scopes& source;
    std::function<ContractionPlan(unsigned)> generate;
    Policy policy;
};
struct OrderSearchResult { ContractionPlan plan; std::size_t candidates; };
using OrderSearchStrategy=Strategy<Semantic::deferred,Engine::contraction,OrderSearchRequest,OrderSearchResult>;
class BaselineOrder final : public OrderSearchStrategy {
public:
    OrderSearchResult execute(OrderSearchRequest request) const override { return {request.generate(0),1}; }
};
class CostedOrderSearch final : public OrderSearchStrategy {
public:
    OrderSearchResult execute(OrderSearchRequest request) const override {
        auto baseline=request.generate(0);
        std::set<Integer> variables;
        for(const auto& scope:request.source) variables.insert(scope.begin(),scope.end());
        std::size_t candidates=1;
        auto consider=[&](unsigned strategy) {
            auto candidate=request.generate(strategy);++candidates;
            if(candidate.width()<=baseline.width() &&
               std::tie(candidate.work(),candidate.workspace_bytes())<std::tie(baseline.work(),baseline.workspace_bytes()))
                baseline=std::move(candidate);
        };
        // Search topology only, with a bounded number of candidates. Large graphs
        // retain the indexed baseline; no numeric tensors are built during search.
        if(variables.size()<=256 && baseline.width()>2) consider(2);
        if(variables.size()<=64 && baseline.width()>2) consider(1);
        return {std::move(baseline),candidates};
    }
};
}
