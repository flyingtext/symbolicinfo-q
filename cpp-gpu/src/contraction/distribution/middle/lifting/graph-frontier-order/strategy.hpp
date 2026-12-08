#pragma once
#include "order.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
struct GraphFrontierRequest {
    const std::vector<std::set<std::size_t>>& adjacency;
    std::size_t frontier_limit;
    Policy policy={};
};
using GraphFrontierStrategy=Strategy<Semantic::distribution,Engine::contraction,GraphFrontierRequest,detail::GraphFrontierOrder>;
class SearchGraphFrontier final:public GraphFrontierStrategy {
public:detail::GraphFrontierOrder execute(GraphFrontierRequest request) const override {
    return detail::graph_frontier_order(request.adjacency,request.frontier_limit,request.policy);
}};
class RetainBlockOrder final:public GraphFrontierStrategy {
public:detail::GraphFrontierOrder execute(GraphFrontierRequest) const override {return {};}
};
inline const GraphFrontierStrategy& graph_frontier_order(const Policy& policy) {
    static const SearchGraphFrontier search;static const RetainBlockOrder retain;
    return policy.enabled("0177")?static_cast<const GraphFrontierStrategy&>(search):retain;
}
}
