#include "carrier/contraction/deferred/middle/lifting/operator_inverses.hpp"
#include "carrier/representation/deferred/middle/component_algebra.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier {
circuit::Rewrite lift_operator_inverses(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;if(!s.context().policy.enabled("0076") || !s.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    if(ops.size()<2 || ops.size()>4096 || algebra_clifford(ops))return r;
    if(ops.size()>cells){r.outcome=circuit::Outcome::cell_budget;return r;}
    auto reduced=cancel_operator_inverses(ops);if(reduced.size()==ops.size())return r;
    auto next=CarrierSlice::operations(s.boundary(),std::move(reduced),s.context(),s.scale(),s.residual(),s.origin());
    r.before=local_slice_cost(s);r.after=local_slice_cost(next);if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(next);r.outcome=circuit::Outcome::applied;return r;
}
}
