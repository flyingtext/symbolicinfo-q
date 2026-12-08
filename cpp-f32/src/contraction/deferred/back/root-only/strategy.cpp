#include "carrier/common/execution/run_telemetry.hpp"
#include "contraction/deferred/back/flat-cells-workspace-reuse/proxy.hpp"
#include "contraction/deferred/back/root-only/strategy.hpp"
#include "contraction/deferred/back/last-use/strategy.hpp"
#include "contraction/deferred/back/unary-fusion/command.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <atomic>
namespace carrier {
std::optional<std::vector<AdaptiveFactor>> DenseProgram::execute_arena(const std::vector<AdaptiveFactor>& factors,
    const RepresentationPolicy& policy,ExecutionStats* stats) const {
    const optimization::OutputFacts collector(policy.optimizations);
    if(stats)stats->used_arena=true;
    struct Workspace {
        std::shared_ptr<const DenseProgram> owner;
        std::vector<std::optional<AdaptiveFactor>> previous;
        std::vector<std::vector<Number>> constants;
        std::vector<Number> arena;
        std::vector<TensorFacts> facts;
        std::optional<std::vector<AdaptiveFactor>> result;
        RepresentationPolicy policy;
    };
    optimization::WorkspaceLease<Workspace> lease(policy.optimizations);
    auto& w=lease.get();
    if(w.owner.get()!=this) {
        w.owner=shared_from_this();w.previous.assign(inputs_,{});w.constants.clear();w.constants.resize(inputs_);
        w.arena.resize(cells_);w.facts.resize(slots_.size());w.result.reset();
    }
    bool changed=false;
    for(std::size_t i=0;i<inputs_;++i) if(!w.previous[i] || w.previous[i]->value_!=factors[i].value_) {
        changed=true;w.result.reset();
        auto& values=w.constants[i];values.resize(slots_[i].size);
        w.facts[i]={};
        const auto selected=factors[i].with_optimizations(policy.optimizations);
        for(std::size_t key=0;key<values.size();++key) {values[key]=selected.at(Integer(key));collector.write(w.facts[i],values[key]);}
        collector.finish(w.facts[i],values);
        w.previous[i]=factors[i];
    }
    if(!changed && w.result && w.policy.walsh==policy.walsh && w.policy.dd==policy.dd &&
       w.policy.trial_work==policy.trial_work && w.policy.minimum_entries==policy.minimum_entries && w.policy.next_operation==policy.next_operation && w.policy.optimizations==policy.optimizations) {if(stats)stats->cache_hit=true;return *w.result;}
    w.result.reset();
    // Capture the caller workspace explicitly: worker TLS belongs to other calls.
    auto& workspace=w;
    for(const auto& layer:layers_) Parallel::for_each(layer.size(),1,[&](std::size_t item) {
        const auto i=layer[item];const auto& instruction=instructions_[i];if(instruction.skip) return;
        std::vector<std::span<const Number>> inputs;std::vector<TensorFacts> facts;
        for(auto id:instruction.inputs) {
            facts.push_back(workspace.facts[id]);
            if(id<inputs_) inputs.emplace_back(workspace.constants[id]);
            else inputs.emplace_back(workspace.arena.data()+slots_[id].offset,slots_[id].size);
        }
        const auto& slot=slots_[inputs_+i];std::span<Number> out(workspace.arena.data()+slot.offset,slot.size);
        if(instruction.producer) {
            workspace.facts[inputs_+i]=optimization::fused_dense_reduce(*instruction.kernel,*instruction.producer,inputs,out,policy.optimizations);
        } else workspace.facts[inputs_+i]=instruction.kernel->execute(inputs,out,facts,policy.optimizations);
    },policy.optimizations);
    std::vector<AdaptiveFactor> result;
    for(auto id:outputs_) {
        const auto& slot=slots_[id];Factor factor{scopes_[id],{}};
        const auto* data=id<inputs_?workspace.constants[id].data():workspace.arena.data()+slot.offset;
        for(std::size_t key=0;key<slot.size;++key) if(!data[key].is_zero()) factor.entries.emplace(Integer(key),data[key]);
        AdaptiveFactor value(factor,policy.optimizations);value.scale_hint_=workspace.facts[id].exponent;
        result.push_back(RunTelemetry::factor_result(value.optimized(policy)));if(stats)++stats->restored_factors;
    }
    w.policy=policy;w.result=result;return result;
}
std::optional<std::vector<AdaptiveFactor>> DenseProgram::execute_materialized(const std::vector<AdaptiveFactor>& factors,const RepresentationPolicy& policy,ExecutionStats* stats) const {
    const optimization::OutputFacts collector(policy.optimizations);
    struct Cache {std::shared_ptr<const DenseProgram> owner;std::vector<AdaptiveFactor> inputs,result;RepresentationPolicy policy;bool ready=false;};
    optimization::WorkspaceLease<Cache> lease(policy.optimizations);
    auto& cache=lease.get();
    const auto& previous=cache.policy;
    bool same=cache.ready && cache.owner.get()==this && cache.inputs.size()==factors.size() && previous.walsh==policy.walsh && previous.dd==policy.dd && previous.trial_work==policy.trial_work && previous.minimum_entries==policy.minimum_entries && previous.next_operation==policy.next_operation && previous.optimizations==policy.optimizations;
    if(same)for(std::size_t i=0;i<factors.size();++i)same &= cache.inputs[i].value_==factors[i].value_;
    if(same) {if(stats)stats->cache_hit=true;return cache.result;}
    cache.ready=false;
    std::vector<std::optional<AdaptiveFactor>> values(slots_.size());
    for(std::size_t i=0;i<inputs_;++i)values[i]=factors[i].with_optimizations(policy.optimizations);
    const auto last=optimization::layer_last_uses(slots_.size(),layers_,instructions_,outputs_);
    std::atomic<std::size_t> restorations=0;
    for(std::size_t level=0;level<layers_.size();++level) {
        const auto& layer=layers_[level];
        Parallel::for_each(layer.size(),1,[&](std::size_t item) {
            const auto i=layer[item];const auto& instruction=instructions_[i];if(instruction.skip)return;
            std::vector<std::vector<Number>> tables(instruction.inputs.size());
            std::vector<std::span<const Number>> inputs;std::vector<TensorFacts> facts(instruction.inputs.size());
            for(std::size_t j=0;j<instruction.inputs.size();++j) {
                const auto id=instruction.inputs[j];auto& table=tables[j];table.resize(slots_[id].size);
                for(std::size_t key=0;key<table.size();++key){table[key]=values[id]->at(Integer(key));collector.write(facts[j],table[key]);}
                collector.finish(facts[j],table);
                inputs.emplace_back(table);
            }
            const auto node=inputs_+i;std::vector<Number> output(slots_[node].size);
            const auto summary=instruction.producer?optimization::fused_dense_reduce(*instruction.kernel,*instruction.producer,inputs,output,policy.optimizations):instruction.kernel->execute(inputs,output,facts,policy.optimizations);
            Factor factor{scopes_[node],{}};
            for(std::size_t key=0;key<output.size();++key)if(!output[key].is_zero())factor.entries.emplace(Integer(key),output[key]);
            AdaptiveFactor value(factor,policy.optimizations);value.scale_hint_=summary.exponent;
            values[node]=RunTelemetry::factor_result(value.optimized(policy));
            if(stats)restorations.fetch_add(1,std::memory_order_relaxed);
        },policy.optimizations);
        // All readers in this layer finish before an intermediate is released.
        for(std::size_t id=inputs_;id<values.size();++id)if(last[id]==level)values[id].reset();
    }
    std::vector<AdaptiveFactor> result;for(auto id:outputs_)result.push_back(values[id]->optimized(policy));
    if(stats)stats->restored_factors=restorations.load(std::memory_order_relaxed);
    cache.owner=shared_from_this();cache.inputs=factors;cache.result=result;cache.policy=policy;cache.ready=true;
    return result;
}

}
namespace carrier::optimization {
std::optional<std::vector<AdaptiveFactor>> RootOnlyExecution::execute(DenseExecutionRequest r) const {return r.program.execute_arena(r.factors,r.policy,r.stats);}
std::optional<std::vector<AdaptiveFactor>> MaterializedExecution::execute(DenseExecutionRequest r) const {return r.program.execute_materialized(r.factors,r.policy,r.stats);}
}
