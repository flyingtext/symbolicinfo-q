#include "carrier/common/execution/run_telemetry.hpp"
#include "contraction/deferred/back/last-use/strategy.hpp"
#include "carrier/contraction/deferred/back/webgpu_graph_program.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <bit>
namespace carrier {
std::shared_ptr<const WebGpuGraphProgram> WebGpuGraphProgram::compile(const DenseKernel::Scopes& initial,
    const std::vector<DenseProgram::Step>& steps,const std::vector<std::size_t>& roots,optimization::Policy policy) {
    if(steps.size()<2 || steps.size()>1024 || initial.size()>1024 || roots.empty()) return {};
    auto p=std::make_shared<WebGpuGraphProgram>();p->scopes_=initial;p->source_steps_=steps;p->source_roots_=roots;p->graph_.optimizations=policy;
    auto scopes=initial;
    std::vector<std::pair<std::uint32_t,std::uint32_t>> slots;
    std::uint32_t cells=0;
    for(const auto& scope:initial) {
        if(scope.size()>10) return {};
        const auto size=1u<<scope.size();slots.emplace_back(cells,size);cells+=size;
        if(cells>65536) return {};
    }
    p->inputs_=slots;
    p->graph_.constants.resize(cells);
    const auto node_count=initial.size()+steps.size();
    for(std::size_t i=0;i<steps.size();++i)for(auto id:steps[i].inputs)if(id>=initial.size()+i)return {};
    for(auto id:roots)if(id>=node_count)return {};
    const auto last=optimization::last_uses(node_count,steps,roots,0,0,steps.size());
    auto allocator=optimization::arena_allocator(policy,true,cells,131072);
    std::size_t metadata=steps.size()*6;
    for(std::size_t i=0;i<steps.size();++i) {
        const auto& step=steps[i];DenseKernel::Scopes input_scopes;
        std::vector<Integer> scope;
        for(auto id:step.inputs) {input_scopes.push_back(scopes[id]);scope=tensor_detail::joined(scope,scopes[id]);}
        auto kernel=DenseKernel::compile(input_scopes,step.variable,10,policy);if(!kernel) return {};
        DenseGraphStep gpu;gpu.dimension=kernel->output_size()*2;
        gpu.eliminated_axis=std::lower_bound(scope.begin(),scope.end(),step.variable)-scope.begin();
        const auto size=gpu.dimension/2;
        const auto offset=allocator->reserve(size);if(!offset)return {};
        gpu.output=static_cast<std::uint32_t>(*offset);cells=static_cast<std::uint32_t>(allocator->cells());
        for(auto id:step.inputs) {
            gpu.offsets.push_back(slots[id].first);
            std::vector<std::uint32_t> masks(scope.size());
            for(std::size_t axis=0;axis<scopes[id].size();++axis)
                masks[std::lower_bound(scope.begin(),scope.end(),scopes[id][axis])-scope.begin()]=1u<<axis;
            const auto base=gpu.projections.size();gpu.projections.resize(base+gpu.dimension);
            for(std::uint32_t key=1;key<gpu.dimension;++key)
                gpu.projections[base+key]=gpu.projections[base+(key&(key-1))]|masks[std::countr_zero(key)];
        }
        metadata+=gpu.offsets.size()+gpu.projections.size();if(metadata>1048576) return {};
        p->work_+=gpu.projections.size();
        slots.emplace_back(gpu.output,size);scopes.push_back(kernel->output_scope());
        p->graph_.steps.push_back(std::move(gpu));
        for(std::size_t id=initial.size();id<slots.size();++id) if(last[id]==i) allocator->release(slots[id].first,slots[id].second);
    }
    p->graph_.cells=cells;
    for(auto id:roots) {p->graph_.roots.push_back(slots[id]);p->outputs_.push_back(scopes[id]);}
    return p;
}
std::optional<std::vector<AdaptiveFactor>> WebGpuGraphProgram::execute(const std::vector<AdaptiveFactor>& factors,const RepresentationPolicy& policy) const {
    if(!policy.optimizations.enabled("0092")){
        const auto fresh=compile(scopes_,source_steps_,source_roots_,policy.optimizations);
        if(!fresh)return {};
        return fresh->execute_prepared(factors,policy);
    }
    return execute_prepared(factors,policy);
}
std::optional<std::vector<AdaptiveFactor>> WebGpuGraphProgram::execute_prepared(
    const std::vector<AdaptiveFactor>& factors,const RepresentationPolicy& policy) const {
    const auto mode=ComputeExecutor::selected();
    if(mode==ComputeBackend::cpu || (mode==ComputeBackend::automatic && (graph_.steps.size()<8 || work_<262144))) return {};
    if(factors.size()!=inputs_.size()) throw std::invalid_argument("GPU graph factor count mismatch");
    struct Workspace {
        std::shared_ptr<const WebGpuGraphProgram> owner;
        DenseComputeGraph graph;
        std::vector<std::optional<AdaptiveFactor>> previous;
        std::optional<std::vector<AdaptiveFactor>> result;
        RepresentationPolicy policy;
    };
    thread_local Workspace workspace;
    if(workspace.owner.get()!=this) {
        workspace.owner=shared_from_this();workspace.graph=graph_;
        workspace.previous.assign(inputs_.size(),{});workspace.result.reset();
    }
    bool unchanged=bool(workspace.result);
    for(std::size_t i=0;i<factors.size();++i)
        unchanged &= workspace.previous[i] && workspace.previous[i]->value_==factors[i].value_;
    if(unchanged && workspace.policy.walsh==policy.walsh && workspace.policy.dd==policy.dd &&
       workspace.policy.trial_work==policy.trial_work && workspace.policy.minimum_entries==policy.minimum_entries && workspace.policy.optimizations==policy.optimizations) return workspace.result;
    workspace.result.reset();auto& graph=workspace.graph;bool floating=false;
    std::map<std::uint32_t,bool> floating_slots;
    for(std::size_t i=0;i<factors.size();++i) {
        const auto [offset,size]=inputs_[i];
        if(factors[i].variables()!=scopes_[i] || factors[i].units()<size/2) return {};
        bool local_floating=false;
        for(std::uint32_t key=0;key<size;++key) {
            const auto value=factors[i].at(Integer(key));
            if(value.is_integer()) {const auto& n=std::get<Integer>(value.value());if(n < -1 || n > 1) return {};}
            else {floating=true;local_floating=true;}
            graph.constants[offset+key]=value.complex();
        }
        floating_slots[offset]=local_floating;
    }
    if(!floating) return {};
    for(const auto& step:graph.steps) {
        bool inexact=false;for(auto offset:step.offsets) inexact|=floating_slots.at(offset);
        if(!inexact) return {}; // An independent all-integer reduction must remain exact.
        floating_slots[step.output]=true;
    }
    graph.optimizations=policy.optimizations;
    const auto values=ComputeExecutor::graph(graph);if(!values) return {};
    std::vector<AdaptiveFactor> result;
    for(std::size_t i=0;i<outputs_.size();++i) {
        Factor factor{outputs_[i],{}};
        for(std::size_t key=0;key<(*values)[i].size();++key) {
            Number value((*values)[i][key]);if(!value.is_zero()) factor.entries.emplace(Integer(key),value);
        }
        result.push_back(RunTelemetry::factor_result(AdaptiveFactor(factor).optimized(policy)));
    }
    workspace.previous.clear();for(const auto& factor:factors) workspace.previous.push_back(factor);
    workspace.result=result;workspace.policy=policy;return result;
}
}
