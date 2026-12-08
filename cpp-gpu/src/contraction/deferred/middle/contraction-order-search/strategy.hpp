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
            if(candidate.width()<=baseline.width() && candidate.work()<=baseline.work() &&
               std::tie(candidate.execution_cost(),candidate.workspace_bytes())<std::tie(baseline.execution_cost(),baseline.workspace_bytes()))
                baseline=std::move(candidate);
        };
        // Search topology only, with a bounded number of candidates. Large graphs
        // retain the indexed baseline; no numeric tensors are built during search.
        if(variables.size()<=256 && baseline.width()>2) consider(2);
        if(variables.size()<=64 && baseline.width()>2) consider(1);
        // Wide networks need order search even when there are more than 256 variables.
        // A bad tie-break can turn a modest conditioned query into an enormous DD.
        if(variables.size()<=2048 && baseline.width()>16) {
            std::vector<std::optional<ContractionPlan>> alternatives(16);
            Parallel::for_each_cooperative(alternatives.size(),1,[&](std::size_t i) {alternatives[i]=request.generate(i==0?1:unsigned(i+2));},request.policy);
            for(auto& candidate:alternatives) {
                ++candidates;
                if(candidate->width()<=baseline.width() && candidate->work()<=baseline.work() &&
                   std::tie(candidate->execution_cost(),candidate->workspace_bytes())<std::tie(baseline.execution_cost(),baseline.workspace_bytes()))
                    baseline=std::move(*candidate);
            }
        }
        return {std::move(baseline),candidates};
    }
};
}
