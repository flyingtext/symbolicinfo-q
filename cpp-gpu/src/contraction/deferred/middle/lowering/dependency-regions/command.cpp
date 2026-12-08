#include "carrier/contraction/deferred/middle/survey_optimization.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "contraction/deferred/middle/execution_estimate.hpp"
namespace carrier::optimization {
namespace {
// Remap local ports through the graph, rather than confusing physical wire IDs
// with a slice's dense target ordinals. Filters and residual programs are fences.
std::optional<CarrierSlice> flatten(const SliceGraph& region,SurveyWork& work) {
    if(!region.boundary().parameters.empty())return {};
    std::map<Integer,Integer> lanes;
    for(std::size_t q=0;q<region.boundary().inputs.size();++q)lanes.emplace(region.boundary().inputs[q].variable,Integer(q));
    std::vector<QuantumOperation> ops;Number scale=1;
    auto origin=region.nodes().front().slice.origin();origin.operations.clear();origin.family={};
    for(const auto& node:region.nodes()) {
        const auto& s=node.slice;const auto* payload=std::get_if<OperationSlicePayload>(&s.payload());
        if(!payload || !s.residual().empty() || s.origin().revision!=origin.revision || s.origin().layer!=origin.layer)return {};
        if(ops.size()+payload->operations.size()>64)return {};
        if(!work.spend(1+payload->operations.size()+s.boundary().inputs.size()))return {};
        std::vector<Integer> local;for(const auto& p:s.boundary().inputs)local.push_back(lanes.at(p.variable));
        auto targets=[&](const std::vector<Integer>& input){std::vector<Integer> result;for(const auto& q:input)result.push_back(local.at(detail::index(q)));return result;};
        auto mask=[&](Integer m){Integer result=0;for(std::size_t q=0;q<local.size();++q)if((m&(Integer(1)<<q))!=0)result|=Integer(1)<<detail::index(local[q]);return result;};
        for(const auto& op:payload->operations) {
            if(const auto* g=std::get_if<Gate>(&op))ops.emplace_back(g->remapped(targets(g->targets())));
            else if(const auto* c=std::get_if<ControlledGate>(&op))ops.emplace_back(ControlledGate(targets(c->controls()),c->kernel().remapped(targets(c->kernel().targets())),c->pattern()));
            else if(const auto* p=std::get_if<PhasePolynomial>(&op)) {
                PhasePolynomial mapped;for(const auto& [m,v]:p->angles)mapped.angles[mask(m)]=v;
                for(const auto& [m,v]:p->exact_angles)mapped.exact_angles[mask(m)]=v;
                ops.emplace_back(std::move(mapped));
            } else if(const auto* w=std::get_if<WalshDiagonal>(&op)) {
                WalshDiagonal mapped;for(const auto& [m,v]:w->coefficients)mapped.coefficients[mask(m)]=v;ops.emplace_back(std::move(mapped));
            } else return {};
        }
        for(const auto& p:s.boundary().inputs)lanes.erase(p.variable);
        for(std::size_t q=0;q<local.size();++q)lanes.emplace(s.boundary().outputs[q].variable,local[q]);
        scale=scale*s.scale();origin.operations.insert(origin.operations.end(),s.origin().operations.begin(),s.origin().operations.end());
    }
    // A graph cut orders external outputs by producer position, not input lane.
    // Keep a canonical inner operator and let a graph boundary carry the wiring.
    auto boundary=region.boundary();
    for(const auto& port:region.boundary().outputs)boundary.outputs.at(detail::index(lanes.at(port.variable)))=port;
    return CarrierSlice::operations(std::move(boundary),std::move(ops),region.context(),std::move(scale),{},std::move(origin));
}
}
SurveyRegionRewrite optimize_survey_region(const SliceGraph& graph,std::size_t begin,std::size_t cells) {
    SurveyRegionRewrite result;
    if(begin>=graph.nodes().size())return result;
    const auto policy=graph.context().policy;
    if(!policy.enabled("0182") && !policy.enabled("0183") && !policy.enabled("0184"))return result;
    // Never dismantle a prepared execution payload. Only unresolved operation
    // slices participate, with the exact original region as the cost baseline.
    if(!std::holds_alternative<OperationSlicePayload>(graph.nodes()[begin].slice.payload()))return result;
    SurveyWork work{cells};
    const auto limit=policy.enabled("0182")?std::min(std::size_t(8),graph.nodes().size()-begin):std::size_t(1);
    for(std::size_t count=limit;count>0;--count) {
        bool eligible=true;const auto& first=graph.nodes()[begin].slice;
        for(std::size_t j=begin;j<begin+count;++j) {
            const auto& s=graph.nodes()[j].slice;
            if(!std::holds_alternative<OperationSlicePayload>(s.payload()) || !s.residual().empty() ||
                s.origin().layer!=first.origin().layer || s.origin().revision!=first.origin().revision){eligible=false;break;}
        }
        if(!eligible)continue;
        if(!work.spend(count))break;
        auto region=graph.region(begin,count);auto source=flatten(region,work);
        if(!source){if(work.exhausted)break;continue;}
        const auto original=CarrierSlice::composite(region);
        auto best=*source;std::string_view rule;
        const auto consider=[&](CarrierSlice candidate,std::string_view id) {
            if(local_slice_cost(candidate)<local_slice_cost(best) && detail::execution_estimate(candidate)<detail::execution_estimate(best)) {
                best=std::move(candidate);rule=id;
            }
        };
        if(policy.enabled("0182"))consider(CarrierSlice::operations(source->boundary(),DependencyRegions::execute(std::get<OperationSlicePayload>(source->payload()).operations,work),source->context(),source->scale(),{},source->origin()),"dependency-regions");
        if(policy.enabled("0183") && !work.exhausted)consider(CarrierSlice::operations(best.boundary(),BoundedRewriteSearch::execute(std::get<OperationSlicePayload>(best.payload()).operations,work,policy),best.context(),best.scale(),{},best.origin()),"bounded-rewrite-search");
        if(policy.enabled("0184") && !work.exhausted)if(auto candidate=ExactLocalTemplates::execute(best,work))consider(std::move(*candidate),"exact-local-templates");
        if(!rule.empty() && !(best.boundary()==region.boundary())) {
            const auto origin=best.origin();
            best=CarrierSlice::composite(SliceGraph(region.boundary(),{{0,best,{}}},region.context()),1,{},origin);
        }
        if(!rule.empty() && local_slice_cost(best)<local_slice_cost(original) && detail::execution_estimate(best)<detail::execution_estimate(original)) {
            auto& r=result.rewrite;r.before=local_slice_cost(original);r.after=local_slice_cost(best);
            r.replacement=std::move(best);r.outcome=circuit::Outcome::applied;r.direction=circuit::Direction::lifting;r.rule=rule;result.count=count;return result;
        }
        if(work.exhausted)break;
    }
    if(work.exhausted)result.rewrite.outcome=circuit::Outcome::cell_budget;
    return result;
}
}
