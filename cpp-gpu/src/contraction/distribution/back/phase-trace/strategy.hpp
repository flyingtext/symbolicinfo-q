#pragma once
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
namespace carrier::optimization {
struct TraceGraphRequest {const PhaseTracePlan& plan;const Integer& observed;};
using TraceGraphStrategy=Strategy<Semantic::distribution,Engine::contraction,TraceGraphRequest,FactorGraph>;
class ReducedTraceGraph final:public TraceGraphStrategy {public:FactorGraph execute(TraceGraphRequest r) const override{return r.plan.reduced_graph(r.observed);}};
class FullTraceGraph final:public TraceGraphStrategy {public:FactorGraph execute(TraceGraphRequest r) const override{
    const NumericBitOperations bits(r.plan.optimizations_);
    auto full=FactorGraph::born_open(*r.plan.source_,{},r.plan.optimizations_);std::vector<Integer> outputs;
    for(std::size_t q=0;q<full.outputs().size();++q)if(bits.test(r.observed,q))outputs.push_back(full.outputs()[q]);
    return FactorGraph::from_factors(full.factors(),std::move(outputs),r.plan.optimizations_);
}};
inline const TraceGraphStrategy& phase_trace_graph(const Policy& p){static const ReducedTraceGraph reduced;static const FullTraceGraph full;return p.enabled("0105")?static_cast<const TraceGraphStrategy&>(reduced):full;}
}
