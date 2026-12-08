#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/common/circuit/registry.hpp"
#include "carrier/contraction/deferred/middle/survey_optimization.hpp"
#include <atomic>
#include "carrier/common/execution/run_telemetry.hpp"
#include "carrier/common/execution/ordered_trials.hpp"
namespace carrier {
namespace {
std::atomic<std::size_t> total_optimizers{0}, total_rounds{0}, maximum_rounds{0}, total_attempts{0}, total_lowerings{0}, total_liftings{0};
struct SlicePayloadCounts {
    std::size_t walsh=0,factor=0,other=0;

    void add(const SliceGraph& graph) {
        for(const auto& node:graph.nodes()) {
            const auto& payload=node.slice.payload();
            if(const auto* composite=std::get_if<std::shared_ptr<const SliceGraph>>(&payload)) {
                add(**composite);
                continue;
            }
            const auto* diagonal=std::get_if<DiagonalSlicePayload>(&payload);
            const auto* factor_payload=diagonal?&diagonal->factor:std::get_if<Factor>(&payload);
            const auto* operations=std::get_if<OperationSlicePayload>(&payload);
            if((factor_payload && factor_payload->spectrum) ||
               (operations && !operations->operations.empty() &&
                std::all_of(operations->operations.begin(),operations->operations.end(),[](const auto& op) {
                    return std::holds_alternative<WalshDiagonal>(op);
                }))) ++walsh;
            else if(factor_payload || std::holds_alternative<FactorizedSlicePayload>(payload)) ++factor;
            else ++other;
        }
    }
};
void record_slice_payloads(const SliceGraph& graph,std::string_view stage) {
    auto* run=RunTelemetry::capture();
    if(!run || !run->records_slices()) return;
    SlicePayloadCounts counts;
    counts.add(graph);
    // The current CarrierSlice variant has no DD or affine payload.
    run->slice_payloads(stage,counts.walsh,0,counts.factor,0,counts.other);
}
RunTelemetry::Counter middle_counter(circuit::Outcome outcome) {
    using Counter=RunTelemetry::Counter;
    switch(outcome) {
    case circuit::Outcome::applied: return Counter::middle_applied;
    case circuit::Outcome::non_improving: return Counter::middle_not_profitable;
    case circuit::Outcome::cell_budget: return Counter::middle_budget_exceeded;
    default: return Counter::middle_not_applicable;
    }
}
std::atomic<std::size_t> empty_nodes{0}, partial_matches{0}, cell_deferrals{0}, terminal_nodes{0}, no_rules{0}, non_improving{0};
}
SliceOptimizationStatistics SliceOptimizer::statistics() {
    return {total_optimizers.load(std::memory_order_relaxed),total_rounds.load(std::memory_order_relaxed),
        maximum_rounds.load(std::memory_order_relaxed),total_attempts.load(std::memory_order_relaxed),
        total_lowerings.load(std::memory_order_relaxed),total_liftings.load(std::memory_order_relaxed),
        empty_nodes.load(std::memory_order_relaxed),partial_matches.load(std::memory_order_relaxed),
        cell_deferrals.load(std::memory_order_relaxed),terminal_nodes.load(std::memory_order_relaxed),
        no_rules.load(std::memory_order_relaxed),non_improving.load(std::memory_order_relaxed)};
}
SliceOptimizer::SliceOptimizer(SliceGraph graph):graph_(std::move(graph)) {
    record_slice_payloads(graph_,"front");
    total_optimizers.fetch_add(1,std::memory_order_relaxed);
    for(std::size_t i=0;i<graph_.nodes().size();++i) {
        const auto& node=graph_.nodes()[i];positions_[node.id]=i;
        for(const auto& port:node.slice.boundary().ports())consumers_[port.variable].insert(node.id);
        enqueue(i);
    }
}
void SliceOptimizer::enqueue(std::size_t i) {
    if(i<graph_.nodes().size()) {const auto& id=graph_.nodes()[i].id;if(queued_.insert(id).second)pending_.push_back(id);}
}
SliceOptimizationProgress SliceOptimizer::resume(SliceOptimizationBudget budget,std::function<bool()> cancelled) {
    for(auto it=blocked_cells_.begin();it!=blocked_cells_.end();) {
        if(budget.cells>it->second){enqueue(positions_.at(it->first));it=blocked_cells_.erase(it);}else ++it;
    }
    SliceOptimizationProgress result;
    std::map<Integer,OrderedTrial<circuit::Rewrite>> prepared;
    while(!pending_.empty() && result.attempts<budget.attempts) {
        if(cancelled && cancelled()){result.cancelled=true;break;}
        if(round_remaining_==0) {
            round_remaining_=pending_.size();++rounds_;
            total_rounds.fetch_add(1,std::memory_order_relaxed);
            auto maximum=maximum_rounds.load(std::memory_order_relaxed);
            while(maximum<rounds_ && !maximum_rounds.compare_exchange_weak(maximum,rounds_,std::memory_order_relaxed)) {}
        }
        const auto id=pending_.front();
        const auto index=positions_.at(id);
        const auto& source=graph_.nodes()[index].slice;
        auto survey=optimization::optimize_survey_region(graph_,index,budget.cells);
        if(!survey.rewrite.replacement && !prepared.count(id)) {
            const auto* ops=std::get_if<OperationSlicePayload>(&source.payload());
            const auto width=compile_parallel_width(source.context().policy,pending_.size()>=4 && (!ops || ops->operations.size()>=8));
            const auto count=std::min({width,pending_.size(),round_remaining_,budget.attempts-result.attempts});
            std::vector<Integer> indices;
            for(std::size_t j=0;j<count;++j)if(!prepared.count(pending_[j]))indices.push_back(pending_[j]);
            std::vector<OrderedTrial<circuit::Rewrite>> trials(indices.size());
            Parallel::for_each_cooperative(indices.size(),1,[&](std::size_t j){
                CompilerParallelScope scope(indices.size()>1);
                trials[j].evaluate([&]{return circuit::Registry::rewrite(graph_.nodes()[positions_.at(indices[j])].slice,budget.cells);});
            },source.context().policy);
            for(std::size_t j=0;j<indices.size();++j)prepared.emplace(indices[j],std::move(trials[j]));
        }
        // Optional search exhaustion falls back to the baseline. A certified
        // region winner does not need another rewrite of its first node.
        const bool use_survey=survey.rewrite.replacement.has_value();
        auto decision=use_survey?std::move(survey.rewrite):prepared.at(id).take();prepared.erase(id);
        auto& replacement=decision.replacement;
        std::size_t region_count=use_survey?survey.count:1;
        if(!replacement && index+1<graph_.nodes().size() && source.context().policy.enabled("0076") &&
            !std::holds_alternative<DiagonalMixerSlicePayload>(source.payload()) &&
            !std::holds_alternative<DiagonalMixerSlicePayload>(graph_.nodes()[index+1].slice.payload())) {
            const auto& next=graph_.nodes()[index+1].slice;
            bool connected=false;
            for(const auto& out:source.boundary().outputs)for(const auto& in:next.boundary().inputs)
                if(out.variable==in.variable)connected=true;
            if(connected && source.origin().revision==next.origin().revision && source.origin().layer==next.origin().layer) {
                auto region=graph_.region(index,2);
                if(region.boundary().inputs.size()<=3 && region.boundary().parameters.empty()) {
                    SliceOrigin origin=source.origin();origin.operations.insert(origin.operations.end(),next.origin().operations.begin(),next.origin().operations.end());
                    auto trial=circuit::Registry::rewrite(CarrierSlice::composite(region,1,{},std::move(origin)),budget.cells);
                    if(trial.replacement){decision=std::move(trial);region_count=2;}
                    else if(trial.outcome==circuit::Outcome::cell_budget){decision=std::move(trial);}
                }
            }
        }
        switch(decision.outcome) {
        case circuit::Outcome::empty: empty_nodes.fetch_add(1,std::memory_order_relaxed);break;
        case circuit::Outcome::partial: partial_matches.fetch_add(1,std::memory_order_relaxed);break;
        case circuit::Outcome::cell_budget: blocked_cells_[id]=budget.cells;cell_deferrals.fetch_add(1,std::memory_order_relaxed);break;
        case circuit::Outcome::terminal: terminal_nodes.fetch_add(1,std::memory_order_relaxed);break;
        case circuit::Outcome::no_rule: no_rules.fetch_add(1,std::memory_order_relaxed);break;
        case circuit::Outcome::non_improving: non_improving.fetch_add(1,std::memory_order_relaxed);break;
        default: break;
        }
        // Do not consume work until a transformation has completed successfully.
        std::set<Integer> affected;
        bool accepted=false;
        if(replacement) {
            for(const auto& port:source.boundary().ports())affected.insert(port.variable);
            auto next=graph_.replaced(index,region_count,std::move(*replacement));
            if(decision.direction==circuit::Direction::lowering)total_lowerings.fetch_add(1,std::memory_order_relaxed);
            else total_liftings.fetch_add(1,std::memory_order_relaxed);
            // Remove only replaced node identities from the reverse wire index.
            for(std::size_t j=index;j<index+region_count;++j) {
                const auto& old=graph_.nodes()[j];
                for(const auto& port:old.slice.boundary().ports()) {
                    affected.insert(port.variable);
                    auto it=consumers_.find(port.variable);
                    if(it!=consumers_.end()){it->second.erase(old.id);if(it->second.empty())consumers_.erase(it);}
                }
                positions_.erase(old.id);blocked_cells_.erase(old.id);prepared.erase(old.id);
            }
            graph_=std::move(next);
            const auto position_end=region_count==1?index+1:graph_.nodes().size();
            for(std::size_t j=index;j<position_end;++j)positions_[graph_.nodes()[j].id]=j;
            const auto& added=graph_.nodes()[index];
            for(const auto& port:added.slice.boundary().ports())consumers_[port.variable].insert(added.id);
            ++result.replacements;accepted=true;
        }
        RunTelemetry::increment(middle_counter(decision.outcome));
        pending_.pop_front();queued_.erase(id);++result.attempts;
        --round_remaining_;total_attempts.fetch_add(1,std::memory_order_relaxed);
        if(accepted) {
            // Surviving identities keep their pending trials and budget deferrals.
            std::size_t position=0;
            for(auto it=pending_.begin();region_count>1 && it!=pending_.end();) {
                if(!positions_.count(*it)) {
                    if(position<round_remaining_)--round_remaining_;
                    queued_.erase(*it);it=pending_.erase(it);
                } else {++it;++position;}
            }
            enqueue(index);if(index)enqueue(index-1);enqueue(index+1);
            for(const auto& variable:affected)if(auto it=consumers_.find(variable);it!=consumers_.end())
                for(const auto& neighbour:it->second)enqueue(positions_.at(neighbour));
        }
    }
    if(!pending_.empty() && !result.cancelled && result.attempts==budget.attempts)
        RunTelemetry::increment(RunTelemetry::Counter::middle_budget_exceeded);
    result.complete=pending_.empty() && blocked_cells_.empty();
    return result;
}
CircuitSliceProgram compile_slice_program(const QuantumCircuit& circuit, optimization::Policy policy) {
    if(circuit.compiled_)if(auto memo=std::atomic_load(&circuit.slice_slot_->value);memo && memo->policy==policy)return *memo->program;
    auto source=circuit.layer_source();source.slice_slot_=std::make_shared<CircuitSliceSlot>();
    auto program=CircuitSliceFront::prepare(source,policy);
    SliceOptimizer optimizer(program.graph);
    SliceOptimizationProgress progress;
    do { progress=optimizer.resume({std::numeric_limits<std::size_t>::max(),65536}); }
    while(!progress.complete && progress.attempts!=0);
    program.graph=optimizer.graph();
    record_slice_payloads(program.graph,"middle");
    if(circuit.compiled_){
        auto memo=std::make_shared<const CircuitSliceMemo>(CircuitSliceMemo{policy,std::make_shared<const CircuitSliceProgram>(program)});
        std::atomic_store(&circuit.slice_slot_->value,std::move(memo));
    }
    return program;
}

}
