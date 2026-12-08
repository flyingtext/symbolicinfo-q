#pragma once
#include "carrier/common/optimization/policy_bound_strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/execution/parallel.hpp"
namespace carrier::optimization {
struct RouteWork {std::size_t count,grain;std::function<void(std::size_t)> evaluate;Policy policy{};};
using RouteCommand=Strategy<Semantic::dynamics,Engine::dynamics,RouteWork,bool>;
class ParallelRouteSearch final : public RouteCommand {
public: bool execute(RouteWork work) const override {Parallel::for_each(work.count,work.grain,work.evaluate,work.policy);return true;}
};
class SerialRouteSearch final : public RouteCommand {
public: bool execute(RouteWork work) const override {for(std::size_t i=0;i<work.count;++i)work.evaluate(i);return false;}
};
inline PolicyBoundStrategy<RouteCommand,RouteWork,bool> route_work(const Policy& policy){
 static const ParallelRouteSearch parallel;static const SerialRouteSearch serial;
 return {policy.enabled("0070")?static_cast<const RouteCommand&>(parallel):serial,policy};
}
}
