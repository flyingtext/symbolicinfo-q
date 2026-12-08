#pragma once
#include "carrier/common/execution/progress.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/middle/equivalence_reducer.hpp"
#include "carrier/contraction/deferred/middle/functional_reducer.hpp"
#include "carrier/contraction/deferred/middle/support_reducer.hpp"

namespace carrier::optimization {
class PinnedKet final {
public:
    struct Prepared {
        std::vector<AdaptiveFactor> tensors;
        ContractionPlan plan;
    };

    static std::optional<Prepared> prepare(const FactorGraph& graph,const Integer& key,
        std::size_t width,const Policy& policy) {
        ProgressScope progress("cpu.amplitude.pinned_ket");
        auto factors=graph.factors();
        const Integer mask=(Integer(1)<<graph.outputs().size())-1;
        const auto observations=graph.observations({Predicate::subcube(mask,key)});
        factors.insert(factors.end(),observations.factors().begin(),observations.factors().end());
        factors=SupportReducer::reduce(factors,policy);
        factors=EquivalenceReducer::reduce(factors,{},policy);
        factors=FunctionalReducer::reduce(std::move(factors),{},policy);
        factors=SupportReducer::reduce(factors,policy);

        std::vector<AdaptiveFactor> tensors;
        for(const auto& factor:factors) {
            AdaptiveFactor tensor(factor,policy);
            if(tensor.zero()) return Prepared{{std::move(tensor)},
                ContractionPlan::compile(ContractionPlan::Scopes(1),{},policy)};
            if(tensor.variables().empty() && tensor.at(0).is_one()) continue;
            tensors.push_back(std::move(tensor));
        }
        tensors=ContractionPlan::refine(std::move(tensors),{},RepresentationPolicy{.optimizations=policy},3);
        ContractionPlan::Scopes scopes;
        for(const auto& tensor:tensors) scopes.push_back(tensor.variables());
        auto plan=ContractionPlan::compile(scopes,{},policy);
        ProgressScope::note("cpu.amplitude.pinned_ket_cost",[&](auto& log) {
            log<<" factors="<<tensors.size()<<" width="<<plan.width()<<" work="<<plan.work();
        });
        if(plan.width()>width || plan.work()>(Integer(1)<<22)) return {};
        return Prepared{std::move(tensors),std::move(plan)};
    }
};
}
