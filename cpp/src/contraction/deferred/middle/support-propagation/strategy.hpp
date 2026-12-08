#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <set>
namespace carrier::optimization {
struct SupportRequest { const std::vector<Factor>& factors;Policy policy{}; };
using SupportStrategy = Strategy<Semantic::deferred, Engine::contraction, SupportRequest, std::vector<Factor>>;
class SupportPropagation final : public SupportStrategy {
public:
    std::vector<Factor> execute(SupportRequest request) const override;
};
// Reference path keeps every constraint for the subsequent exact contraction.
class UnreducedSupport final : public SupportStrategy {
public:
    std::vector<Factor> execute(SupportRequest request) const override { return request.factors; }
};
}
