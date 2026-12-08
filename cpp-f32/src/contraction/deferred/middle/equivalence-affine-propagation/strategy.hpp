#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <set>
namespace carrier::optimization {
struct EquivalenceRequest { const std::vector<Factor>& factors; const std::set<Integer>& retained; Policy policy{}; };
using EquivalenceStrategy = Strategy<Semantic::deferred, Engine::contraction, EquivalenceRequest, std::vector<Factor>>;
class EquivalencePropagation final : public EquivalenceStrategy {
public:
    std::vector<Factor> execute(EquivalenceRequest request) const override;
};
// Reference path keeps every constraint for the subsequent exact contraction.
class UnreducedEquivalence final : public EquivalenceStrategy {
public:
    std::vector<Factor> execute(EquivalenceRequest request) const override { return request.factors; }
};
}
