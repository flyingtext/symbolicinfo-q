#include "representation/deferred/middle/tensor-train-initial-state/strategy.hpp"
#include "contraction/distribution/back/scalar_product.hpp"
#include "contraction/deferred/middle/product-and-component-paths/strategy.hpp"
#include "carrier/common/numeric/born_mass.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <algorithm>
#include "carrier/common/execution/progress.hpp"
#include "carrier/contraction/deferred/back/grouped_gather_plan.hpp"
#include "carrier/contraction/deferred/middle/functional_reducer.hpp"
#include "contraction/distribution/back/conditioned-order-cache/proxy.hpp"
#include "carrier/contraction/deferred/middle/equivalence_reducer.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/middle/support_reducer.hpp"
#include <set>
#include "carrier/common/execution/parallel.hpp"
namespace carrier {
struct FactorContraction::PlanCache {
    std::shared_ptr<const optimization::ConditionalOrderQuery> query;
    explicit PlanCache(const optimization::Policy& policy)
        : query(optimization::conditional_order_query(policy,[policy](const auto& key) {
            return std::make_shared<const ContractionPlan>(ContractionPlan::compile(key.first,key.second,policy));
        })) {}
    auto get(optimization::ConditionalOrderKey key) const { return query->get(std::move(key)); }
};

FactorContraction::FactorContraction(const FactorGraph& graph, RepresentationPolicy policy) : plans_(std::make_shared<PlanCache>(policy.optimizations)),policy_(policy) {
    const std::set<Integer> outputs(graph.outputs().begin(),graph.outputs().end());
    auto reduced=GroupedGatherPlan::execute(graph,outputs,16,nullptr,policy_.optimizations);
    for(;;) {
        auto next=SupportReducer::reduce(outputs.empty()?reduced:
            FunctionalReducer::reduce(EquivalenceReducer::reduce(reduced,outputs,policy_.optimizations),outputs,policy_.optimizations),policy_.optimizations);
        std::erase_if(next,[](const Factor& f) {
            const auto& values=f.spectrum?*f.spectrum:f.entries;
            return f.variables.empty() && values.size()==1 && values.begin()->second.is_one();
        });
        const bool same=next.size()==reduced.size() && std::equal(next.begin(),next.end(),reduced.begin(),[](const auto& a,const auto& b) {
            return a.variables==b.variables && a.entries==b.entries && a.spectrum==b.spectrum;
        });
        reduced=std::move(next);
        if(same) break;
    }
    std::vector<std::optional<AdaptiveFactor>> ready(reduced.size());
    Parallel::for_each(ready.size(),16,[&](std::size_t i) {
        ready[i]=AdaptiveFactor(reduced[i],policy_.optimizations).optimized(policy_);
    },policy_.optimizations);
    for (auto& factor:ready) factors_.push_back(std::move(*factor));
}
FactorContraction FactorContraction::prepare_queries(const FactorGraph& graph,std::size_t max_scope,bool search,optimization::Policy optimizations) {
    auto result=ProgressScope::run("cpu.frontier.reduce",[&] {
        return FactorContraction(graph,RepresentationPolicy{.optimizations=optimizations});
    });
    const std::set<Integer> retained(graph.outputs().begin(),graph.outputs().end());
    if(search && retained.size()>16 && retained.size()<=128) {
        ProgressScope planning("cpu.frontier.preview");
        ContractionPlan::Scopes scopes;
        for(const auto& factor:result.factors_) scopes.push_back(factor.variables());
        const ContractionPlan::Topology topology(std::move(scopes));
        std::optional<Integer> best;
        std::size_t selected=max_scope;
        for(const auto candidate:{std::size_t(2),std::size_t(4),max_scope}) {
            if(candidate>max_scope) continue;
            const auto preparation=ContractionPlan::preview(topology,retained,candidate,optimizations);
            Integer query_work=0;
            // Early and middle-prefix queries have different elimination costs.
            for(const auto fixed:{std::size_t(0),retained.size()/2}) {
                auto remaining=preparation.output_scopes();
                std::set<Integer> assignments;
                for(std::size_t i=0;i<fixed;++i) assignments.insert(graph.outputs()[graph.outputs().size()-i-1]);
                for(auto& scope:remaining) std::erase_if(scope,[&](const auto& v){return assignments.contains(v);});
                query_work+=ContractionPlan::preview(remaining,{graph.outputs()[graph.outputs().size()-fixed-1]},std::numeric_limits<std::size_t>::max(),optimizations).work();
            }
            const Integer score=preparation.work()+8*query_work;
            if(!best || score<*best) {best=score;selected=candidate;}
        }
        max_scope=selected;
    }
    {
        ProgressScope execution("cpu.frontier.eliminate");
        while (result.step(Integer(Parallel::concurrency()),retained,max_scope)!=0) {}
    }
    // Fuse only equal, bounded output scopes; never join independent components.
    std::map<std::vector<Integer>,AdaptiveFactor> outputs;
    std::vector<AdaptiveFactor> rest;
    const optimization::NumberProduct product(optimizations);
    detail::ScalarProduct scalars;
    bool has_scalar=false;
    for (auto& factor:result.factors_) {
        const auto scope=factor.variables();
        if(scope.empty()) {
            has_scalar=true;
            scalars.multiply(factor.at(0),product);
            continue;
        }
        if (scope.size()>max_scope || !std::all_of(scope.begin(),scope.end(),
                [&](const Integer& v){return retained.contains(v);})) {
            rest.push_back(std::move(factor)); continue;
        }
        auto found=outputs.find(scope);
        if (found==outputs.end()) outputs.emplace(scope,std::move(factor));
        else found->second=found->second.multiplied(factor,result.policy_);
    }
    if(has_scalar) scalars.emit([&](Number value) {
        Factor scalar;
        if(!value.is_zero()) scalar.entries.emplace(0,std::move(value));
        rest.emplace_back(std::move(scalar),optimizations);
    });
    for (auto& [scope,factor]:outputs) {
        (void)scope;
        if (Integer(factor.units())>result.peak_entries_) result.peak_entries_=factor.units();
        rest.push_back(std::move(factor));
    }
    result.factors_=std::move(rest);
    return result;
}
FactorContraction FactorContraction::with_observations(const FactorGraph& graph) const {
    auto result=*this;
    // Reuse compiled factors while allowing conditions to expose new structure.
    // Observations can expose new separability; keep bounded representation trials enabled.
    // Apply known output assignments before planning. Keep their indicators so
    // a subsequent split on an already fixed axis still returns a zero branch.
    std::map<Integer,bool> fixed;
    for(const auto& factor:graph.factors()) {
        if(!factor.spectrum && factor.variables.size()==1 && factor.entries.size()==1 &&
           factor.entries.begin()->second.is_one()) {
            const auto& [assignment,value]=*factor.entries.begin();
            (void)value;
            if(assignment!=0 && assignment!=1) continue;
            auto [it,inserted]=fixed.emplace(factor.variables[0],assignment==1);
            if(!inserted && it->second!=(assignment==1)) {
                result.factors_={AdaptiveFactor(Factor{{},{}},policy_.optimizations)};
                return result;
            }
        }
    }
    for(auto& factor:result.factors_) {
        const auto variables=factor.variables();
        for(const auto& variable:variables)
            if(auto it=fixed.find(variable);it!=fixed.end()) factor=factor.conditioned(variable,it->second,policy_.optimizations);
    }
    for (const auto& factor:graph.factors()) result.factors_.push_back(AdaptiveFactor(factor,policy_.optimizations));
    return result;
}
std::array<Number,2> FactorContraction::split(const Integer& variable) const {
    const optimization::NumberProduct product(policy_.optimizations);
    if (variable<0) throw std::invalid_argument("negative split variable");
    const auto cursor=contracted({variable});
    std::array<detail::ScalarProduct,2> result;
    for(const auto& factor:cursor.factors_)
        for(std::size_t i=0;i<2;++i)
            result[i].multiply(factor.at(factor.variables().empty()?Integer(0):Integer(i)),product);
    return {result[0].absolute(),result[1].absolute()};
}
std::optional<Number> FactorContraction::product_mass(const std::vector<Integer>& outputs,const Integer& mask,const Integer& pattern) const {
    if(mask<0 || pattern<0) throw std::invalid_argument("negative subcube");
    return optimization::component_strategy(policy_.optimizations).mass(*this,outputs,mask,pattern);
}
FactorContraction FactorContraction::contracted(const std::set<Integer>& retained,std::size_t max_scope,
                                               std::size_t memo_units,const Integer& workspace_bytes) const {
    if(workspace_bytes<0) throw std::invalid_argument("negative contraction workspace target");
    for(const auto& factor:factors_) if(factor.zero()) {
        auto zero=*this; zero.factors_={AdaptiveFactor(Factor{{},{}},policy_.optimizations)}; return zero;
    }
    std::set<Integer> before;
    for(const auto& f:factors_) before.insert(f.variables().begin(),f.variables().end());
    for(const auto& v:retained) before.erase(v);
    auto refined=*this;
    refined.factors_=ContractionPlan::refine(factors_,retained,policy_,std::min(max_scope,std::size_t(4)));
    for(const auto& f:refined.factors_) for(const auto& v:f.variables()) before.erase(v);
    refined.eliminated_+=before.size();
    return refined.contracted_refined(retained,max_scope,memo_units,workspace_bytes);
}
FactorContraction FactorContraction::contracted_refined(const std::set<Integer>& retained,std::size_t max_scope,
    std::size_t memo_units,const Integer& workspace_bytes) const {
    ContractionPlan::Scopes scopes;
    std::set<Integer> eliminated;
    for(const auto& f:factors_) { scopes.push_back(f.variables()); eliminated.insert(f.variables().begin(),f.variables().end()); }
    const auto plan=plans_->get({std::move(scopes),retained});
    auto result=*this;
    if(plan->width()>max_scope || (workspace_bytes!=0 && plan->workspace_bytes()>workspace_bytes)) {
        if(auto memo=ContractionPlan::sliced(factors_,policy_,retained,max_scope,memo_units,workspace_bytes)) {
            result.factors_=std::move(*memo);
            for(const auto& v:retained) eliminated.erase(v);
            result.eliminated_+=eliminated.size();return result;
        }
        if(auto components=optimization::component_strategy(policy_.optimizations).contract(*this,retained,max_scope,memo_units,workspace_bytes)) return *components;
        std::optional<Integer> cut;
        std::size_t best=0;
        for(const auto& variable:plan->largest_scope()) if(!retained.contains(variable)) {
            std::size_t degree=0;
            for(const auto& factor:factors_) degree+=std::binary_search(factor.variables().begin(),factor.variables().end(),variable);
            if(!cut || degree>best) { cut=variable; best=degree; }
        }
        if(!cut) throw std::length_error("retained scope exceeds contraction budget");
        std::array<std::optional<AdaptiveFactor>,2> terms;
        auto evaluate=[&](std::size_t value) {
            auto branch=*this;
            for(auto& factor:branch.factors_) factor=factor.conditioned(*cut,value!=0,policy_.optimizations);
            auto reduced=branch.contracted(retained,max_scope,memo_units,workspace_bytes);
            AdaptiveFactor product(Factor{{},{{0,1}}},policy_.optimizations);
            for(const auto& factor:reduced.factors_) product=product.multiplied(factor,policy_);
            terms[value]=std::move(product);
        };
        // A workspace target accounts for one branch's concurrently live layers.
        if(workspace_bytes!=0) {evaluate(0);evaluate(1);}
        else Parallel::for_each(2,1,evaluate,policy_.optimizations);
        result.factors_={terms[0]->added(*terms[1],policy_.optimizations)};
    } else result.factors_=plan->execute(factors_,policy_);
    for(const auto& v:retained) eliminated.erase(v);
    result.eliminated_+=eliminated.size();
    return result;
}
bool FactorContraction::complete() const {
    return std::all_of(factors_.begin(),factors_.end(),[](const AdaptiveFactor& f){ return f.variables().empty(); });
}
Integer FactorContraction::step(const Integer& budget,const std::set<Integer>& retained,std::size_t max_scope) {
    struct Bucket { Integer variable; std::vector<std::size_t> factors; std::set<Integer> scope; };
    std::vector<std::vector<Integer>> scopes;
    for (const auto& factor:factors_) {
        if (factor.zero()) { factors_={AdaptiveFactor(Factor{{},{}},policy_.optimizations)}; return 0; }
        scopes.push_back(factor.variables());
    }
    std::vector<Bucket> selected;
    std::vector<bool> used(factors_.size(),false);
    while (Integer(selected.size())<budget && selected.size()<Parallel::concurrency()) {
        std::map<Integer,Bucket> buckets;
        for (std::size_t i=0;i<scopes.size();++i) for (const auto& variable:scopes[i]) {
            if (retained.contains(variable)) continue;
            auto& bucket=buckets[variable]; bucket.variable=variable;
            bucket.factors.push_back(i);
            bucket.scope.insert(scopes[i].begin(),scopes[i].end());
        }
        if (buckets.empty()) break;
        auto best=buckets.begin();
        for (auto it=buckets.begin();it!=buckets.end();++it)
            if (it->second.scope.size()<best->second.scope.size()) best=it;
        if (best->second.scope.size()>max_scope) break;
        auto bucket=std::move(best->second);
        // Simulate the serial heuristic, and stop as soon as its next choice
        // consumes an output of this batch. Never reorder expensive eliminations.
        if (std::any_of(bucket.factors.begin(),bucket.factors.end(),
                        [&](auto i){return i>=factors_.size();})) break;
        for (auto i:bucket.factors) { used[i]=true; scopes[i].clear(); }
        auto output=bucket.scope; output.erase(bucket.variable);
        scopes.emplace_back(output.begin(),output.end());
        selected.push_back(std::move(bucket));
    }
    if (selected.empty()) return 0;
    struct Result { std::optional<AdaptiveFactor> value; Integer walsh=0,dd=0,peak=0; };
    std::vector<Result> results(selected.size());
    Parallel::for_each(selected.size(),1,[&](std::size_t i) {
        const auto& bucket=selected[i]; auto& result=results[i];
        AdaptiveFactor merged(Factor{{},{{0,1}}},policy_.optimizations);
        for (auto index:bucket.factors) {
            const auto& factor=factors_[index];
            if (merged.backend()==TensorBackend::walsh || factor.backend()==TensorBackend::walsh) ++result.walsh;
            if (merged.backend()==TensorBackend::dd || factor.backend()==TensorBackend::dd) ++result.dd;
            merged=merged.multiplied(factor,policy_);
            if (Integer(merged.units())>result.peak) result.peak=merged.units();
        }
        result.value=merged.summed(bucket.variable,policy_);
    },policy_.optimizations);
    std::vector<AdaptiveFactor> rest;
    for (std::size_t i=0;i<factors_.size();++i) if (!used[i]) rest.push_back(std::move(factors_[i]));
    for (auto& result:results) {
        walsh_steps_+=result.walsh; dd_steps_+=result.dd;
        if (result.peak>peak_entries_) peak_entries_=result.peak;
        auto parts=result.value->decomposed(policy_);
        rest.insert(rest.end(),std::make_move_iterator(parts.begin()),std::make_move_iterator(parts.end()));
    }
    factors_=std::move(rest); eliminated_+=selected.size();
    return Integer(selected.size());
}
FactorContraction FactorContraction::advance(Integer variables) const {
    if (variables < 0) throw std::invalid_argument("negative factor contraction budget");
    auto next = *this;
    while (variables > 0 && !next.complete()) { variables-=next.step(variables); }
    return next;
}
Number FactorContraction::result() const {
    const optimization::NumberProduct product(policy_.optimizations);
    if (!complete()) throw std::logic_error("factor contraction is not complete");
    detail::ScalarProduct value;
    for(const auto& f:factors_) value.multiply(f.at(0),product);
    return value.absolute();
}
Real FactorContraction::mass(const QuantumCircuit& circuit, const std::vector<Predicate>& conditions,optimization::Policy optimizations) {
    if(circuit.initial_state() && circuit.operations().empty() && optimization::initial_state(optimizations).preserves_bonds()) {
        Integer mask=0,pattern=0;bool supported=true;
        for(const auto& condition:conditions) {
            if(condition.is_empty()) return 0;
            if(condition.is_all()) continue;
            const auto* cube=std::get_if<Subcube>(&condition.data());
            if(!cube) {supported=false;break;}
            if(((pattern^cube->pattern)&mask&cube->mask)!=0) return 0;
            mask|=cube->mask;pattern|=cube->pattern;
        }
        if(supported) {
            return checked_born_mass(circuit.initial_state()->mass(mask,pattern,optimizations),"invalid TT Born mass");
        }
    }
    FactorContraction contraction(FactorGraph::born(circuit,conditions,optimizations),RepresentationPolicy{.optimizations=optimizations});
    while (!contraction.complete()) contraction.step(Integer(Parallel::concurrency()));
    return checked_born_mass(contraction.result(),"invalid Born mass after contraction");
}
} // namespace carrier
