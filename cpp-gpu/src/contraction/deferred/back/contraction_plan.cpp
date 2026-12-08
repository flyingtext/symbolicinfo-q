#include "carrier/common/execution/run_telemetry.hpp"
#include "contraction/distribution/back/snapshot-query-lifetimes/strategy.hpp"
#include "contraction/deferred/back/budget/proxy.hpp"
#include "contraction/deferred/middle/small-interaction-bitsets/strategy.hpp"
#include "contraction/deferred/back/local-variable-ordinals/strategy.hpp"
#include "contraction/deferred/back/result-lru-budget/proxy.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "contraction/deferred/middle/contraction-order-search/strategy.hpp"
#include "contraction/deferred/back/topology-plan-cache/proxy.hpp"
#include <deque>
#include <list>
#include <bit>
#include <unordered_map>
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/contraction/deferred/back/webgpu_dense_contraction.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include <mutex>
#include "carrier/contraction/deferred/back/webgpu_graph_program.hpp"

namespace carrier {
struct ContractionPlan::Memo {
    optimization::ResultMemo results;
    std::mutex mutex;
    std::shared_ptr<const DenseProgram> dense;
    bool dense_checked=false;
    optimization::Policy dense_policy;
    std::shared_ptr<const WebGpuGraphProgram> gpu_graph;
    bool gpu_checked=false;
    optimization::Policy gpu_policy;
};
ContractionPlan ContractionPlan::compile(const Scopes& source,const std::set<Integer>& retained,optimization::Policy policy) {
    return cached(source,retained,std::numeric_limits<std::size_t>::max(),true,policy);
}
ContractionPlan ContractionPlan::compile(const Topology& source,const std::set<Integer>& retained,optimization::Policy policy) {
    return cached(source.scopes(),retained,std::numeric_limits<std::size_t>::max(),true,policy,source.fingerprint_,source.source_);
}
ContractionPlan ContractionPlan::preview(const Topology& source,const std::set<Integer>& retained,std::size_t limit,optimization::Policy policy) {
    return cached(source.scopes(),retained,limit,false,policy,source.fingerprint_,source.source_);
}
ContractionPlan ContractionPlan::cached(const Scopes& source,const std::set<Integer>& retained,std::size_t limit,bool full,optimization::Policy policy,
    std::optional<std::size_t> fingerprint,std::shared_ptr<const Scopes> owner) {
    static const optimization::BudgetOwners<optimization::CachedTopology> owners;
    const auto& topology=owners.get(policy.enabled("0099"),[&]{return std::make_unique<optimization::CachedTopology>(std::max<std::size_t>(4096,WorkspaceBudget::automatic(policy)/64));});
    const auto& selected=optimization::topology_query(policy,topology);
    auto shared=selected.get({source,retained,limit,full,policy,fingerprint,std::move(owner)},[&] {
        auto plan=std::make_shared<ContractionPlan>(full?compile_uncached(source,retained,policy):greedy(source,retained,0,limit,policy));
        std::size_t bytes=0;
        for(const auto& scope:plan->output_scopes_)bytes+=sizeof(scope)+scope.size()*sizeof(Integer);
        for(const auto& step:plan->steps_)bytes+=sizeof(step)+step.inputs.size()*sizeof(std::size_t);
        plan->memo_.reset();
        return optimization::TopologyBuild{std::move(plan),bytes};
    });
    // Only topology is shared. Each request owns a fresh numeric memo.
    auto result=*shared;
    result.memo_=std::make_shared<Memo>();
    return result;
}
ContractionPlan ContractionPlan::compile_uncached(const Scopes& source,const std::set<Integer>& retained,optimization::Policy policy) {
    const optimization::CostedOrderSearch searched;
    const optimization::BaselineOrder baseline;
    const optimization::OrderSearchStrategy& strategy=policy.enabled("0006")
        ?static_cast<const optimization::OrderSearchStrategy&>(searched):static_cast<const optimization::OrderSearchStrategy&>(baseline);
    auto selected=strategy.execute({source,[&](unsigned strategy) {
        return greedy(source,retained,strategy,std::numeric_limits<std::size_t>::max(),policy);
    },policy});
    selected.plan.candidates_=selected.candidates;
    return std::move(selected.plan);
}
ContractionPlan ContractionPlan::preview(const Scopes& source,const std::set<Integer>& retained,std::size_t limit,optimization::Policy policy) {
    return cached(source,retained,limit,false,policy);
}
ContractionPlan ContractionPlan::greedy(const Scopes& source,const std::set<Integer>& retained,unsigned strategy,std::size_t limit,optimization::Policy policy) {
    return optimization::label_planner(policy).execute({source,retained,strategy,limit,nullptr,policy});
}
ContractionPlan ContractionPlan::greedy_local(const Scopes& source,const std::set<Integer>& retained,unsigned strategy,std::size_t limit,optimization::Policy policy) {
    ContractionPlan plan; plan.order_strategy_=strategy;plan.inputs_=source.size(); plan.memo_=std::make_shared<Memo>();
    Scopes scopes=source;
    std::vector<bool> alive(source.size(),true);
    std::vector<std::size_t> levels(source.size(),0);
    std::map<Integer,std::set<std::size_t>> incidence;
    for(std::size_t i=0;i<scopes.size();++i) for(const auto& v:scopes[i]) incidence[v].insert(i);
    auto neighbors=strategy==1?optimization::neighbor_graph(source,policy):nullptr;
    auto scope_of=[&](const Integer& v) {
        std::set<Integer> result;
        for(auto i:incidence.at(v)) result.insert(scopes[i].begin(),scopes[i].end());
        return result;
    };
    std::set<std::pair<std::size_t,Integer>> queue;
    std::map<Integer,std::size_t> costs;
    for(const auto& [v,indices]:incidence) if(!retained.contains(v)) {
        (void)indices; costs[v]=scope_of(v).size(); queue.emplace(costs[v],v);
    }
    std::uint64_t tie_state=0x9e3779b97f4a7c15ULL*strategy;
    using FillScore=std::tuple<std::size_t,std::size_t,Integer>;
    std::set<FillScore> fill_queue;
    std::map<Integer,FillScore> fill_scores;
    if(strategy==1)for(const auto& [v,indices]:incidence)if(!retained.contains(v)) {
        (void)indices;const auto [missing,degree]=neighbors->score(v);
        auto score=FillScore{missing,degree,v};fill_queue.insert(score);fill_scores.emplace(v,std::move(score));
    }
    while(!queue.empty()) {
        Integer v=queue.begin()->second;
        if(strategy==2) {
            const auto cost=queue.begin()->first;
            // IDs are arbitrary precision; scan only the tied minimum bucket.
            auto end=queue.begin();while(end!=queue.end() && end->first==cost) ++end;
            v=std::prev(end)->second;
        }
        if(strategy>=3) {
            const auto cost=queue.begin()->first;
            auto end=queue.begin();std::size_t count=0;while(end!=queue.end() && end->first==cost) {++end;++count;}
            tie_state^=tie_state>>12;tie_state^=tie_state<<25;tie_state^=tie_state>>27;
            auto chosen=queue.begin();std::advance(chosen,(tie_state*0x2545f4914f6cdd1dULL)%count);v=chosen->second;
        }
        if(strategy==1)v=std::get<2>(*fill_queue.begin());
        auto scope=scope_of(v);
        if(scope.size()>limit) break;
        std::set<Integer> fill_affected;
        if(strategy==1) {
            for(const auto& u:scope)for(auto index:incidence.at(u))fill_affected.insert(scopes[index].begin(),scopes[index].end());
            for(const auto& u:fill_affected)if(auto it=fill_scores.find(u);it!=fill_scores.end()){fill_queue.erase(it->second);fill_scores.erase(it);}
        }
        Step step{v,{},0};
        step.inputs.assign(incidence.at(v).begin(),incidence.at(v).end());
        if(scope.size()>plan.width_) { plan.width_=scope.size(); plan.largest_scope_.assign(scope.begin(),scope.end()); }
        plan.work_+=(Integer(1)<<scope.size())*step.inputs.size();
        // Structural arithmetic + streamed cells + address work, not elapsed time.
        const Integer dimension=Integer(1)<<scope.size();
        Integer streamed=dimension/2;
        for(auto input:step.inputs) streamed+=Integer(1)<<scopes[input].size();
        plan.execution_cost_+=dimension*step.inputs.size()*8+streamed*2+dimension*step.inputs.size();
        for(const auto& affected:scope) if(auto c=costs.find(affected);c!=costs.end())
            queue.erase({c->second,affected});
        for(auto i:step.inputs) {
            step.level=std::max(step.level,levels[i]); alive[i]=false;
            for(const auto& u:scopes[i]) incidence[u].erase(i);
        }
        scope.erase(v); incidence.erase(v); costs.erase(v);
        plan.intermediate_scope_=std::max(plan.intermediate_scope_,scope.size());
        if(neighbors)neighbors->eliminate(v,scope);
        const auto output=scopes.size(); scopes.emplace_back(scope.begin(),scope.end());
        alive.push_back(true); levels.push_back(step.level+1);
        for(const auto& u:scope) incidence[u].insert(output);
        for(const auto& u:scope) if(!retained.contains(u)) {
            costs[u]=scope_of(u).size(); queue.emplace(costs[u],u);
        }
        if(strategy==1)for(const auto& u:fill_affected)if(incidence.contains(u) && !retained.contains(u)) {
            const auto [missing,degree]=neighbors->score(u);auto score=FillScore{missing,degree,u};
            fill_queue.insert(score);fill_scores.emplace(u,std::move(score));
        }
        if(plan.layers_.size()<=step.level) plan.layers_.resize(step.level+1);
        plan.layers_.mutable_values()[step.level].push_back(plan.steps_.size());
        plan.steps_.push_back(std::move(step));
    }
    for(std::size_t i=0;i<alive.size();++i) if(alive[i]) {plan.outputs_.push_back(i);plan.output_scopes_.push_back(scopes[i]);}
    // Estimate live dynamic cells, including simultaneous layer temporaries.
    // Immutable input storage and the bounded result memo are separate budgets.
    Integer live=0,peak=0;
    for(const auto& layer:plan.layers_) {
        Integer temporary=0;
        for(auto index:layer) temporary+=Integer(7)*(Integer(1)<<scopes[plan.inputs_+index].size());
        const Integer current=live+temporary;
        if(current>peak) peak=current;
        for(auto index:layer) {
            for(auto input:plan.steps_[index].inputs) if(input>=plan.inputs_) live-=Integer(1)<<scopes[input].size();
            live+=Integer(1)<<scopes[plan.inputs_+index].size();
        }
    }
    plan.workspace_bytes_=peak*(2*sizeof(Number)+2*sizeof(Integer)+6*sizeof(void*));
    return plan;
}
void ContractionPlan::record_plan(const std::vector<AdaptiveFactor>& factors,std::string_view kind,
                                  std::size_t cuts,std::optional<Integer> work_items,std::size_t dense_inputs) const {
    auto* run=RunTelemetry::capture();
    if(!run)return;
    std::size_t sparse=0,walsh=0,dd=0,gf2=0;
    for(const auto& factor:factors) {
        switch(factor.backend()) {
        case TensorBackend::sparse: {
            ++sparse;
            // GF(2) is a property of a sparse unit-weight support, not a
            // fourth storage backend. Check whether its affine hull is full.
            const auto& entries=std::get<Factor>(*factor.value_).entries;
            if(!std::has_single_bit(entries.size())) break;
            std::map<unsigned,Integer> pivots;
            const auto origin=entries.begin()->first;
            bool unit=true;
            for(const auto& [key,value]:entries) {
                if(!value.is_one()) {unit=false;break;}
                Integer row=key^origin;
                while(row!=0) {
                    const auto bit=boost::multiprecision::msb(row);
                    const auto [it,inserted]=pivots.try_emplace(bit,row);
                    if(inserted) break;
                    row^=it->second;
                }
            }
            if(unit && pivots.size()==static_cast<std::size_t>(std::countr_zero(entries.size()))) ++gf2;
            break;
        }
        case TensorBackend::walsh: ++walsh;break;
        case TensorBackend::dd: ++dd;break;
        }
    }
    constexpr std::string_view orders[]={"min_scope","min_fill","min_scope_reverse_ties"};
    const auto order=order_strategy_<3?orders[order_strategy_]:"min_scope_seeded_ties";
    run->plan([&](auto& out) {
        out<<kind<<','<<order<<','<<order_strategy_<<','<<candidates_<<','<<width_<<','
           <<intermediate_scope_<<','<<cuts<<','<<(Integer(1)<<cuts)<<',';
        if(work_items)out<<*work_items;
        out<<','<<steps_.size()<<','<<sparse<<','<<walsh<<','<<dd<<','<<dense_inputs<<','<<gf2;
    });
}
std::vector<AdaptiveFactor> ContractionPlan::execute(const std::vector<AdaptiveFactor>& factors,
                                                   const RepresentationPolicy& policy,bool allow_gpu) const {
    if(factors.size()!=inputs_) throw std::invalid_argument("plan input count mismatch");
    if(!steps_.empty()) record_plan(factors,"elimination",0);
    const auto memo=optimization::SnapshotExecution(policy.optimizations).memo(memo_);
    if(allow_gpu && ComputeExecutor::selected()!=ComputeBackend::cpu && layers_.size()>=2 && steps_.size()>=2 &&
       (is_gpu_backend(ComputeExecutor::selected()) || work_>=262144)) {
        std::shared_ptr<const WebGpuGraphProgram> graph;bool checked;
        {std::lock_guard lock(memo->mutex);graph=memo->gpu_graph;checked=memo->gpu_checked && memo->gpu_policy==policy.optimizations;}
        if(!checked) {
            DenseKernel::Scopes scopes;for(const auto& factor:factors) scopes.push_back(factor.variables());
            std::vector<DenseProgram::Step> steps;for(const auto& step:steps_) steps.push_back({step.variable,step.inputs,step.level});
            auto candidate=WebGpuGraphProgram::compile(scopes,steps,outputs_,policy.optimizations);
            std::lock_guard lock(memo->mutex);
            memo->gpu_graph=candidate;memo->gpu_checked=true;memo->gpu_policy=policy.optimizations;
            graph=std::move(candidate);
        }
        if(graph) if(auto result=graph->execute(factors,policy)) return *result;
    }
    // Compile the dense schedule lazily; sparse inputs retain the adaptive path.
    bool eligible=steps_.size()>=2 && (!allow_gpu || !is_gpu_backend(ComputeExecutor::selected()));
    if(allow_gpu && ComputeExecutor::selected()==ComputeBackend::automatic)
        for(const auto& layer:layers_) if(layer.size()>=8) {eligible=false;break;}
    for(const auto& factor:factors) if(factor.variables().size()>10 ||
        factor.units()<(std::size_t(1)<<std::min(factor.variables().size(),std::size_t(10)))/2) {eligible=false;break;}
    if(eligible) {
        std::shared_ptr<const DenseProgram> program;bool checked;
        {std::lock_guard lock(memo->mutex);program=memo->dense;checked=memo->dense_checked && memo->dense_policy==policy.optimizations;}
        if(!checked) {
            DenseKernel::Scopes scopes;for(const auto& factor:factors) scopes.push_back(factor.variables());
            std::vector<DenseProgram::Step> steps;for(const auto& step:steps_) steps.push_back({step.variable,step.inputs,step.level});
            auto candidate=DenseProgram::compile(scopes,steps,outputs_,65536,policy.optimizations);
            std::lock_guard lock(memo->mutex);
            memo->dense=candidate;memo->dense_checked=true;memo->dense_policy=policy.optimizations;
            program=std::move(candidate);
        }
        if(program) if(auto result=program->execute(factors,policy)) {RunTelemetry::cpu_contraction();return *result;}
    }
    if(!steps_.empty() && (!allow_gpu || ComputeExecutor::selected()==ComputeBackend::cpu)) RunTelemetry::cpu_contraction();
    std::vector<std::optional<AdaptiveFactor>> slots(inputs_+steps_.size());
    for(std::size_t i=0;i<inputs_;++i) slots[i]=factors[i].with_optimizations(policy.optimizations);
    for(const auto& layer:layers_) {
        const auto backend=allow_gpu?ComputeExecutor::selected():ComputeBackend::cpu;
        if(backend==ComputeBackend::cpu || (backend==ComputeBackend::automatic && layer.size()<8)) {
            RunTelemetry::cpu_contraction();
            Parallel::for_each_cooperative(layer.size(),1,[&](std::size_t item) {
                const auto index=layer[item];const auto& step=steps_[index];
                std::vector<AdaptiveFactor> inputs;
                for(auto input:step.inputs) inputs.push_back(*slots[input]);
                if(auto cached=memo->results.find(index,policy,inputs)) slots[inputs_+index]=std::move(*cached);
                else {
                    auto dense=DenseContraction::apply(inputs,step.variable,policy,10,false);
                    AdaptiveFactor value(Factor{{},{{0,1}}},policy.optimizations);
                    if(!dense) for(std::size_t i=0;i<inputs.size();++i) {
                auto consumer=policy;
                if(i+1==inputs.size())consumer.next_operation=RepresentationPolicy::NextOperation::sum;
                value=value.multiplied(inputs[i],consumer);
            }
                    auto output=dense?std::move(*dense):value.summed(step.variable,policy);
                    memo->results.put(index,policy,std::move(inputs),output);slots[inputs_+index]=std::move(output);
                }
                for(auto input:step.inputs) slots[input].reset();
            },policy.optimizations);
            continue;
        }
        std::vector<std::vector<AdaptiveFactor>> pending(layer.size());
        std::vector<Integer> eliminated(layer.size());
        std::vector<std::optional<AdaptiveFactor>> cached(layer.size());
        Parallel::for_each_cooperative(layer.size(),1,[&](std::size_t item) {
            const auto index=layer[item];const auto& step=steps_[index];
            eliminated[item]=step.variable;
            for(auto input:step.inputs) pending[item].push_back(*slots[input]);
            cached[item]=memo->results.find(index,policy,pending[item]);
            if(cached[item]) pending[item].clear();
        },policy.optimizations);
        // Same-layer nodes have no dependencies: dispatch them together.
        auto gpu=WebGpuDenseContraction::apply(pending,eliminated,policy);
        Parallel::for_each_cooperative(layer.size(),1,[&](std::size_t item) {
            const auto index=layer[item];const auto& step=steps_[index];
            if(cached[item]) slots[inputs_+index]=std::move(*cached[item]);
            else {
                auto dense=std::move(gpu[item]);
                if(!dense) {
                    RunTelemetry::cpu_contraction();
                    dense=DenseContraction::apply(pending[item],step.variable,policy,10,false);
                }
                AdaptiveFactor value(Factor{{},{{0,1}}},policy.optimizations);
                if(!dense) for(const auto& input:pending[item]) value=value.multiplied(input,policy);
                auto output=dense?std::move(*dense):value.summed(step.variable,policy);
                memo->results.put(index,policy,std::move(pending[item]),output);
                slots[inputs_+index]=std::move(output);
            }
            for(auto input:step.inputs) slots[input].reset();
        },policy.optimizations);
    }
    std::vector<AdaptiveFactor> result;
    for(auto output:outputs_) result.push_back(slots[output]->with_optimizations(policy.optimizations));
    return result;
}
}
