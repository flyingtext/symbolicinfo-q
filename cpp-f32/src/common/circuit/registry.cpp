#include "carrier/contraction/deferred/middle/lifting/diagonal-accumulation/strategy.hpp"
#include "carrier/contraction/deferred/middle/lowering/structured-control/command.hpp"
#include "contraction/deferred/middle/execution_estimate.hpp"
#include "carrier/representation/deferred/front/component_algebra.hpp"
#include "carrier/contraction/deferred/middle/lowering/component_algebra.hpp"
#include "carrier/contraction/deferred/middle/lifting/operator_inverses.hpp"
#include "carrier/representation/deferred/front/boundary_phase.hpp"
#include "carrier/contraction/deferred/middle/lowering/boundary_phase.hpp"
#include "carrier/representation/deferred/front/product_update.hpp"
#include "carrier/contraction/deferred/middle/lowering/product_update.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_binding.hpp"
#include "carrier/contraction/deferred/middle/lowering/diagonal_mixer.hpp"
#include "carrier/representation/deferred/front/diagonal_product_mixer.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "carrier/representation/deferred/front/quadratic_path.hpp"
#include "carrier/contraction/deferred/middle/lowering/quadratic_path.hpp"
#include "carrier/representation/deferred/front/boolean_phase.hpp"
#include "carrier/contraction/deferred/middle/lowering/boolean_phase.hpp"
#include "carrier/representation/deferred/front/phase_slice_recognition.hpp"
#include "carrier/contraction/deferred/middle/lowering/phase_rule.hpp"
#include "carrier/contraction/deferred/middle/lifting/phase_rule.hpp"
#include "carrier/representation/deferred/front/local_region_recognition.hpp"
#include "carrier/contraction/deferred/middle/lowering/local_region_rules.hpp"
#include "carrier/contraction/deferred/middle/lifting/local_region_rules.hpp"
#include "carrier/representation/deferred/front/specialized_recognition.hpp"
#include "carrier/contraction/deferred/middle/lowering/structured_rules.hpp"
#include "carrier/contraction/deferred/middle/lifting/structured_rules.hpp"
#include <atomic>
#include <tuple>
#include "carrier/common/execution/ordered_trials.hpp"
namespace carrier::circuit {
namespace {
#define CARRIER_FRONT_RULE(id,family,engine,semantic,fn) Rule{id,family,Engine::engine,Semantic::semantic,Stage::front,Direction::none,Payload::operations,fn,nullptr,nullptr},
#define CARRIER_MIDDLE_RULE(id,family,engine,semantic,direction,payload,fn) Rule{id,family,Engine::engine,Semantic::semantic,Stage::middle,Direction::direction,Payload::payload,nullptr,fn,nullptr},
#define CARRIER_BACK_RULE(id,family,engine,semantic,payload,fn) Rule{id,family,Engine::engine,Semantic::semantic,Stage::back,Direction::none,Payload::payload,nullptr,nullptr,fn},
#define CARRIER_NETWORK_RULE(id,family,engine,semantic,payload,fn) Rule{id,family,Engine::engine,Semantic::semantic,Stage::back,Direction::none,Payload::payload,nullptr,nullptr,nullptr,fn},
#define CARRIER_EXECUTION_RULE(id,family,engine,semantic,payload,fn) Rule{id,family,Engine::engine,Semantic::semantic,Stage::back,Direction::none,Payload::payload,nullptr,nullptr,nullptr,nullptr,fn},
const Rule entries[]{
#include "diagonal-accumulation/registration.inc"
#include "structured-control/registration.inc"
#include "product-update/registration.inc"
#include "diagonal-product-mixer/registration.inc"
#include "boundary-phase/registration.inc"
#include "phase-affine/registration.inc"
#include "quadratic-path/registration.inc"
#include "conjugation-shell/registration.inc"
#include "boolean-phase/registration.inc"
#include "affine-permutation/registration.inc"
#include "shared-control/registration.inc"
#include "clifford-frame/registration.inc"
#include "commuting-pauli/registration.inc"
#include "conserved-sector/registration.inc"
#include "component-algebra/registration.inc"
#include "low-rank-pair/registration.inc"
#include "diagonal-region/registration.inc"
#include "bounded-boundary-region/registration.inc"
};
#undef CARRIER_EXECUTION_RULE
#undef CARRIER_FRONT_RULE
#undef CARRIER_MIDDLE_RULE
#undef CARRIER_BACK_RULE
#undef CARRIER_NETWORK_RULE
struct Counters { std::atomic<std::size_t> attempts{0},applied{0},rejected{0},errors{0}; };
Counters counters[std::size(entries)];
const std::vector<std::size_t>& eligible_rules(Engine engine,Semantic semantic,Stage stage,Payload input=Payload::operations) {
    using Key=std::tuple<Engine,Semantic,Stage,Payload>;
    static const auto index=[] {
        std::map<Key,std::vector<std::size_t>> result;
        for(std::size_t i=0;i<std::size(entries);++i) {
            const auto& r=entries[i];
            if((r.stage==Stage::front && r.recognize)||(r.stage==Stage::middle && r.transform))
                result[{r.engine,r.semantic,r.stage,r.stage==Stage::front?Payload::operations:r.input}].push_back(i);
        }
        return result;
    }();
    static const std::vector<std::size_t> empty;
    auto it=index.find({engine,semantic,stage,input});return it==index.end()?empty:it->second;
}

Payload payload(const CarrierSlice& s) {
    if(std::holds_alternative<BoundaryPhaseSlicePayload>(s.payload()))return Payload::boundary_phase;
    if(std::holds_alternative<DiagonalMixerSlicePayload>(s.payload()))return Payload::diagonal_mixer;
    if(std::holds_alternative<OperationSlicePayload>(s.payload()))return Payload::operations;
    if(std::holds_alternative<PhaseSlicePayload>(s.payload()))return Payload::phase;
    if(std::holds_alternative<DiagonalSlicePayload>(s.payload()))return Payload::diagonal;
    if(std::holds_alternative<Factor>(s.payload()))return Payload::tensor;
    if(std::holds_alternative<FactorizedSlicePayload>(s.payload()))return Payload::factorized;
    return Payload::composite;
}
template<class F,class Accepted> auto invoke(std::size_t i,F action,Accepted accepted) {
    auto& c=counters[i];c.attempts.fetch_add(1,std::memory_order_relaxed);
    try {auto value=action();(accepted(value)?c.applied:c.rejected).fetch_add(1,std::memory_order_relaxed);return value;}
    catch(...){c.errors.fetch_add(1,std::memory_order_relaxed);throw;}
}
}
std::span<const Rule> Registry::rules(){return entries;}
std::vector<RuleStatistics> Registry::statistics(){
    std::vector<RuleStatistics> result;
    for(std::size_t i=0;i<std::size(entries);++i){const auto& c=counters[i];result.push_back({entries[i].id,c.attempts.load(),c.applied.load(),c.rejected.load(),c.errors.load()});}
    return result;
}
std::optional<Candidate> Registry::recognize(std::span<const QuantumOperation> ops,const Integer& qubits,optimization::Policy policy,std::size_t* scanned,Engine engine,Semantic semantic) {
    if(engine==Engine::representation && semantic==Semantic::deferred)
    for(std::size_t i=0;i<ops.size();++i)if(const auto* c=std::get_if<ControlledGate>(&ops[i])) {
        if(i==0){if(scanned)*scanned=1;return Candidate{1,c->support(),{},"structured-control"};}
        ops=ops.first(i);break;
    }
    const auto& eligible=eligible_rules(engine,semantic,Stage::front);
    std::size_t examined=std::numeric_limits<std::size_t>::max();
    std::optional<Candidate> selected;
    using Trial=std::pair<std::optional<Candidate>,std::size_t>;
    ordered_trials(eligible.size(),compile_parallel_width(policy,ops.size()>=512),policy,
        [&](std::size_t j){std::size_t local=0;auto candidate=entries[eligible[j]].recognize(ops,qubits,policy,&local);return Trial{std::move(candidate),local};},
        [&](std::size_t j,auto take){
            auto result=invoke(eligible[j],take,[](const Trial& r){return bool(r.first);});
            examined=std::min(examined,std::max(std::size_t(1),result.second));
            if(result.first){selected=std::move(result.first);return true;}return false;
        });
    if(scanned)*scanned=selected?selected->consumed:examined==std::numeric_limits<std::size_t>::max()?0:examined;
    return selected;
}

Rewrite Registry::rewrite(const CarrierSlice& source,std::size_t cells,Engine engine,Semantic semantic) {
    if(const auto* ops=std::get_if<OperationSlicePayload>(&source.payload());engine==Engine::contraction && semantic==Semantic::deferred && ops && has_controlled(ops->operations)) {
        for(std::size_t i=0;i<std::size(entries);++i)if(entries[i].id=="structured-control-lowering")
            return invoke(i,[&]{return entries[i].transform(source,cells);},[](const auto& r){return r.outcome==Outcome::applied;});
    }
    Rewrite decision;decision.outcome=Outcome::no_rule;
    const auto& eligible=eligible_rules(engine,semantic,Stage::middle,payload(source));
    // The immutable registry's execution compatibility is independent of the
    // candidate. Compute it once instead of scanning every accepted rewrite.
    unsigned execution_payloads=0;
    for(const auto& rule:entries)if(rule.execute && rule.family==source.origin().family)
        execution_payloads|=1u<<static_cast<unsigned>(rule.input);
    const bool execution_region=execution_payloads!=0;
    std::optional<std::tuple<bool,Integer,Integer>> best_cost;
    std::size_t accepted_candidates=0;
    const auto* operations=std::get_if<OperationSlicePayload>(&source.payload());
    ordered_trials(eligible.size(),compile_parallel_width(source.context().policy,operations && operations->operations.size()>=512),source.context().policy,
        [&](std::size_t j){
            const auto& rule=entries[eligible[j]];
            auto next=rule.transform(source,cells);
            if(next.replacement) {
                if(next.outcome!=Outcome::applied || !(next.replacement->boundary()==source.boundary()) || !(next.replacement->context()==source.context()))
                    throw std::logic_error("circuit rewrite violated boundary/context contract");
                if(next.after>=next.before){next.replacement.reset();next.outcome=Outcome::non_improving;}
            } else if(next.outcome==Outcome::applied)throw std::logic_error("circuit rewrite omitted replacement");
            next.direction=rule.direction;next.rule=rule.id;return next;
        },[&](std::size_t j,auto take){
            auto result=invoke(eligible[j],take,[](const auto& r){return r.outcome==Outcome::applied;});
            if(result.replacement) {
                const auto estimate=carrier::detail::execution_estimate(*result.replacement);
                const bool compatible=!execution_region || (execution_payloads & (1u<<static_cast<unsigned>(payload(*result.replacement))));
                // Losing an execution interface forces conversion of the entire
                // enclosing region, not just this local candidate.
                auto cost=std::tuple{!compatible,estimate.first,estimate.second};
                if(!best_cost || cost<*best_cost){best_cost=std::move(cost);decision=std::move(result);}
                return ++accepted_candidates==4;
            }
            if(best_cost)return false;
            if(decision.outcome==Outcome::no_rule || (decision.outcome!=Outcome::cell_budget && result.outcome!=Outcome::unmatched))decision=std::move(result);
            return false;
        });
    if(decision.outcome==Outcome::no_rule && engine==Engine::contraction && semantic==Semantic::deferred && (payload(source)==Payload::boundary_phase || payload(source)==Payload::diagonal_mixer || payload(source)==Payload::diagonal || payload(source)==Payload::tensor || payload(source)==Payload::factorized))decision.outcome=Outcome::terminal;
    return decision;
}
FactorSliceBinding Registry::bind_network(const CarrierSlice& source,const std::vector<Integer>& wires,bool conjugated,const std::function<Integer()>& fresh) {
    for(std::size_t i=0;i<std::size(entries);++i)if(entries[i].engine==Engine::contraction && entries[i].semantic==Semantic::deferred && entries[i].stage==Stage::back && entries[i].network_bind && entries[i].input==payload(source))
        return invoke(i,[&]{return entries[i].network_bind(source,wires,conjugated,fresh);},[](const auto&){return true;});
    throw std::invalid_argument("no registered network binding for payload");
}
DiagonalSliceBinding Registry::bind(const CarrierSlice& source,const std::vector<Integer>& wires,bool conjugated,Engine engine,Semantic semantic) {
    for(std::size_t i=0;i<std::size(entries);++i)if(entries[i].engine==engine && entries[i].semantic==semantic && entries[i].stage==Stage::back && entries[i].bind && entries[i].input==payload(source))
        return invoke(i,[&]{return entries[i].bind(source,wires,conjugated);},[](const auto&){return true;});
    throw std::invalid_argument("no registered circuit binding for payload");
}
}

namespace carrier::circuit {
std::shared_ptr<DiagonalMixerKernel> Registry::execution(const CircuitSliceProgram& program,std::size_t extra_bytes,bool points){
    if(program.graph.nodes().empty())return {};
    for(const auto& node:program.graph.nodes())if(!std::holds_alternative<DiagonalMixerSlicePayload>(node.slice.payload()))return {};
    for(std::size_t i=0;i<std::size(entries);++i)if(entries[i].execute && entries[i].input==Payload::diagonal_mixer)
        return invoke(i,[&]{return entries[i].execute(program,extra_bytes,points);},[](const auto& p){return bool(p);});
    return {};
}
}
