#pragma once
#include "dynamics/dynamics/back/routing-edge-delta/kernel.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
template<class Distance> struct RouteDeltaRequest {const ::optimization::Routes& routes;::optimization::RouteMove move;Distance distance;};
template<class Distance> using RouteDeltaStrategy=Strategy<Semantic::dynamics,Engine::dynamics,RouteDeltaRequest<Distance>,Real>;
template<class Distance> class EdgeRouteDelta final : public RouteDeltaStrategy<Distance> {
public: Real execute(RouteDeltaRequest<Distance> r) const override{return ::optimization::edge_delta(r.routes,r.move,r.distance);}
};
template<class Distance> class FullRouteDelta final : public RouteDeltaStrategy<Distance> {
public: Real execute(RouteDeltaRequest<Distance> r) const override {
 if(!r.move.kind)return Real(0);
 auto changed=r.routes;::optimization::apply_move(changed,r.move);
 auto cost=[&](const auto& routes){Real total=0;for(const auto& route:routes){std::size_t previous=0;for(auto city:route){total+=r.distance(previous,city);previous=city;}total+=r.distance(previous,0);}return total;};
 return Real(cost(changed)-cost(r.routes));
}
};
}
namespace optimization {
template<class Distance> carrier::Real move_delta(const Routes& routes,RouteMove move,Distance distance,carrier::optimization::Policy policy={}) {
 static const carrier::optimization::EdgeRouteDelta<Distance> edge;
 static const carrier::optimization::FullRouteDelta<Distance> full;
 const carrier::optimization::RouteDeltaStrategy<Distance>& strategy=policy.enabled("0068")?static_cast<const carrier::optimization::RouteDeltaStrategy<Distance>&>(edge):full;
 return strategy.execute({routes,move,distance});
}
}
