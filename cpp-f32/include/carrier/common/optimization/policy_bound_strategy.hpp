#pragma once
#include <utility>
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
// Capture the selected immutable policy at a strategy boundary. Requests with
// reference members remain lightweight and retain their existing lifetime.
template<class Interface,class Request,class Result>
class PolicyBoundStrategy final : public Interface {
 const Interface& strategy_;Policy policy_;
public:
 PolicyBoundStrategy(const Interface& strategy,Policy policy):strategy_(strategy),policy_(std::move(policy)){}
 Result execute(Request request)const override{request.policy=policy_;return strategy_.execute(request);}
};
}
