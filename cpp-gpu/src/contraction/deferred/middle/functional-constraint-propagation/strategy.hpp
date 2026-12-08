#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <set>
#include <utility>
namespace carrier::optimization {
struct FunctionalRequest { std::vector<Factor> factors; const std::set<Integer>& retained; Policy policy{}; };
using FunctionalStrategy = Strategy<Semantic::deferred, Engine::contraction, FunctionalRequest, std::vector<Factor>>;
class FunctionalPropagation final : public FunctionalStrategy {
public:
    std::vector<Factor> execute(FunctionalRequest request) const override;
};
// Reference path keeps every constraint for the subsequent exact contraction.
class UnreducedFunctional final : public FunctionalStrategy {
public:
    std::vector<Factor> execute(FunctionalRequest request) const override { return std::move(request.factors); }
};
}
