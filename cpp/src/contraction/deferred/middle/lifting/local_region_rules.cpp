#include "carrier/contraction/deferred/middle/lifting/local_region_rules.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
namespace carrier {
circuit::Rewrite lift_diagonal_region(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;
    if(!s.context().policy.enabled("0176") || s.boundary().inputs.size()>3 || !s.boundary().parameters.empty())return r;
    const auto& ops=std::get<OperationSlicePayload>(s.payload()).operations;
    if(ops.size()<2)return r;
    for(const auto& op:ops)if(const auto* g=std::get_if<Gate>(&op);g?!g->diagonal():std::holds_alternative<QuantumFilter>(op))return r;
    const auto n=std::size_t(1)<<s.boundary().inputs.size();
    if(n*n>cells){r.outcome=circuit::Outcome::cell_budget;return r;}
    // Keep the scale and residual outside the numeric kernel; they are not folded twice.
    const auto matrix=local_slice_matrix(CarrierSlice::operations(s.boundary(),ops,s.context()),cells);
    Factor f;for(const auto& p:s.boundary().inputs)f.variables.push_back(p.variable);
    for(std::size_t x=0;x<n;++x)if(!(matrix[x*n+x]==Number(0)))f.entries.emplace(Integer(x),matrix[x*n+x]);
    auto candidate=CarrierSlice::diagonal(s.boundary(),std::move(f),s.context(),s.scale(),s.residual(),s.origin());
    r.before=local_slice_cost(s);r.after=local_slice_cost(candidate);
    if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(candidate);r.outcome=circuit::Outcome::applied;return r;
}
circuit::Rewrite lift_bounded_region(const CarrierSlice& s,std::size_t cells) {
    circuit::Rewrite r;
    if(!s.context().policy.enabled("0076") || s.boundary().inputs.size()>3 || !s.boundary().parameters.empty())return r;
    if(const auto* ops=std::get_if<OperationSlicePayload>(&s.payload());ops && ops->operations.size()<2)return r;
    const auto n=std::size_t(1)<<s.boundary().inputs.size();
    if(n*n>cells){r.outcome=circuit::Outcome::cell_budget;return r;}
    // Dense allocation and cubic multiplication remain bounded by 3 open wires.
    // The final decision compares actual nonzeros and variable costs, not gate count.
    std::vector<Number> matrix;
    try{matrix=local_slice_matrix(s,cells);}catch(const std::length_error&){r.outcome=circuit::Outcome::cell_budget;return r;}
    Factor f;for(const auto& p:s.boundary().inputs)f.variables.push_back(p.variable);
    for(const auto& p:s.boundary().outputs)f.variables.push_back(p.variable);
    for(std::size_t y=0;y<n;++y)for(std::size_t x=0;x<n;++x)if(!(matrix[y*n+x]==Number(0)))f.entries.emplace(Integer(x+n*y),matrix[y*n+x]);
    auto candidate=CarrierSlice::tensor(s.boundary(),std::move(f),s.context(),1,{},s.origin());
    r.before=local_slice_cost(s);r.after=local_slice_cost(candidate);
    if(r.after>=r.before){r.outcome=circuit::Outcome::non_improving;return r;}
    r.replacement=std::move(candidate);r.outcome=circuit::Outcome::applied;return r;
}
}
