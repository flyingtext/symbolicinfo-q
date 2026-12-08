#include "carrier/common/execution/progress.hpp"
#include "carrier/contraction/deferred/back/ket_lowering.hpp"
#include "carrier/contraction/deferred/back/layer_plan.hpp"
#include "contraction/deferred/back/boundary-route-cost/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/contraction/individual/back/amplitude_boundary_plan.hpp"
namespace carrier {
std::shared_ptr<AmplitudeBoundaryPlan> AmplitudeBoundaryPlan::prepare(const QuantumCircuit& source,const LayerPlan* layers,bool& layer_execution,optimization::Policy policy) {
    ProgressScope progress("cpu.amplitude.boundary_plan");
        auto original=std::make_shared<AmplitudeBoundaryPlan>(FactorGraph::ket_open(source,policy),policy);
        if(policy.enabled("0166")) {
        std::size_t rewritten=0;auto graph=KetLowering::open(source,&rewritten,policy);
        if(rewritten) {auto candidate=std::make_shared<AmplitudeBoundaryPlan>(graph,policy);if(candidate->score()<original->score()) original=std::move(candidate);}
        if(layers && LayerPlan::score(layers->graph(),policy)<original->score()) {
            auto candidate=std::make_shared<AmplitudeBoundaryPlan>(layers->graph(),policy);
            if(candidate->score()<original->score()) {original=std::move(candidate);layer_execution=true;}
        }
        }
        return original;
}
struct AmplitudeBoundaryPlan::Row {
    AdaptiveFactor source;
    std::vector<std::pair<Integer,std::size_t>> bits;
    mutable std::mutex mutex;
    mutable std::map<Integer,AdaptiveFactor> cache;
    explicit Row(AdaptiveFactor value):source(std::move(value)) {}
};
AmplitudeBoundaryPlan::AmplitudeBoundaryPlan(const FactorGraph& graph,optimization::Policy policy) : optimizations_(policy) {
    if(!policy.enabled("0166")){unprepared_=graph;return;}
    const auto frontier=FactorContraction::prepare_queries(graph,3,false,policy);
    std::map<Integer,std::size_t> outputs;
    for(std::size_t q=0;q<graph.outputs().size();++q) outputs.emplace(graph.outputs()[q],q);
    for(const auto& factor:frontier.factors()) {
        auto row=std::make_shared<Row>(factor);
        for(const auto& variable:factor.variables()) if(auto it=outputs.find(variable);it!=outputs.end()) row->bits.emplace_back(variable,it->second);
        rows_.push_back(std::move(row));
    }
    ContractionPlan::Scopes scopes;for(const auto& factor:pinned(0)) scopes.push_back(factor.variables());
    compact_=ContractionPlan::preview(scopes,{},3,optimizations_);
}
std::vector<AdaptiveFactor> AmplitudeBoundaryPlan::pinned(const Integer& key) const {
    const optimization::NumericBitOperations bits(optimizations_);
    std::vector<AdaptiveFactor> values;values.reserve(rows_.size());
    for(const auto& row:rows_) {
        if(row->bits.empty()) {values.push_back(row->source);continue;}
        Integer pattern=0;for(std::size_t i=0;i<row->bits.size();++i) if(bits.test(key,row->bits[i].second)) bits.set(pattern,i);
        std::lock_guard lock(row->mutex);
        if(auto found=row->cache.find(pattern);found!=row->cache.end()) {values.push_back(found->second);continue;}
        auto value=row->source;
        for(std::size_t i=0;i<row->bits.size();++i) value=value.conditioned(row->bits[i].first,bits.test(pattern,i),optimizations_);
        if(row->cache.size()>=64) row->cache.erase(row->cache.begin());
        row->cache.emplace(pattern,value);values.push_back(std::move(value));
    }
    return values;
}
std::vector<AdaptiveFactor> AmplitudeBoundaryPlan::bind(const Integer& key) const {
    if(unprepared_) {
        const Integer mask=(Integer(1)<<unprepared_->outputs().size())-1;
        auto pinned=FactorContraction(*unprepared_,RepresentationPolicy{.optimizations=optimizations_}).with_observations(unprepared_->observations({Predicate::subcube(mask,key)}));
        return pinned.factors();
    }
    return compact_.execute(pinned(key),RepresentationPolicy{false,false,0,4,optimizations_},false);
}
std::tuple<std::size_t,Integer,Integer> AmplitudeBoundaryPlan::score() const {
    if(unprepared_)return optimization::boundary_route_score(*unprepared_,optimizations_);
    return optimization::boundary_route_score(compact_.output_scopes(),optimizations_);
}
}
