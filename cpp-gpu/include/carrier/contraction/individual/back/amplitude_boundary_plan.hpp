#pragma once
#include <tuple>
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
namespace carrier {
class LayerPlan;
// An immutable open-ket topology with bounded, shared output-boundary rows.
class AmplitudeBoundaryPlan final : public optimization::StageAction<optimization::Semantic::individual,optimization::Engine::contraction> {
public:
    static std::shared_ptr<AmplitudeBoundaryPlan> prepare(const QuantumCircuit&,const LayerPlan*,bool&,optimization::Policy);
    explicit AmplitudeBoundaryPlan(const FactorGraph&,optimization::Policy policy = {});
    std::vector<AdaptiveFactor> bind(const Integer&) const;
    std::tuple<std::size_t,Integer,Integer> score() const;
private:
    optimization::Policy optimizations_;
    std::optional<FactorGraph> unprepared_;
    struct Row;
    std::vector<std::shared_ptr<Row>> rows_;
    ContractionPlan compact_;
    std::vector<AdaptiveFactor> pinned(const Integer&) const;
};
}
