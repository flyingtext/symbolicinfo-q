#include "contraction/deferred/back/root-only/strategy.hpp"
#include "contraction/deferred/back/last-use/strategy.hpp"
#include "contraction/deferred/back/unary-fusion/command.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <algorithm>
namespace carrier {
std::shared_ptr<const DenseProgram> DenseProgram::compile(const DenseKernel::Scopes& scopes,const std::vector<Step>& steps,
    const std::vector<std::size_t>& outputs,std::size_t budget,optimization::Policy policy) {
    if(steps.empty() || scopes.size()>1024 || steps.size()>1024) return {};
    auto p=std::make_shared<DenseProgram>();p->inputs_=scopes.size();p->scopes_=scopes;p->outputs_=outputs;
    std::size_t constants=0;
    for(const auto& scope:scopes) {
        if(scope.size()>10) return {};
        const auto count=std::size_t(1)<<scope.size();
        if(count>budget-constants) return {};
        constants+=count;p->slots_.push_back({0,count});
    }
    const auto node_count=scopes.size()+steps.size();
    for(const auto& step:steps)for(auto input:step.inputs)if(input>=node_count)return {};
    for(auto id:outputs)if(id>=node_count)return {};
    for(std::size_t i=0;i<steps.size();++i) {
        const auto& step=steps[i];DenseKernel::Scopes inputs;
        if(step.level>=steps.size()) return {};
        for(auto id:step.inputs) if(id>=scopes.size() && (id>=scopes.size()+i || steps[id-scopes.size()].level>=step.level)) return {};
        for(auto id:step.inputs) {if(id>=p->scopes_.size()) return {};inputs.push_back(p->scopes_[id]);}
        auto kernel=DenseKernel::compile(inputs,step.variable,10,policy);if(!kernel) return {};
        Instruction instruction{kernel,{},step.inputs,false};
        p->instructions_.push_back(std::move(instruction));
        p->scopes_.push_back(kernel->output_scope());p->slots_.push_back({0,kernel->output_size()});
        if(p->layers_.size()<=step.level) p->layers_.resize(step.level+1);
        p->layers_[step.level].push_back(i);
    }
    std::vector<std::vector<std::size_t>> fusion_inputs;for(const auto& step:steps)fusion_inputs.push_back(step.inputs);
    std::vector<std::size_t> fusion_sizes;for(const auto& slot:p->slots_)fusion_sizes.push_back(slot.size);
    const auto fusion=optimization::fusion_plan({scopes.size(),fusion_inputs,outputs,fusion_sizes},policy);
    optimization::apply_dense_fusion(fusion,p->instructions_,p->slots_,scopes.size(),p->fused_);
    const auto last=optimization::layer_last_uses(p->slots_.size(),p->layers_,p->instructions_,outputs);
    auto allocator=optimization::arena_allocator(policy,true,0,budget);
    std::vector<std::vector<std::size_t>> releases(p->layers_.size());
    for(std::size_t id=scopes.size();id<p->slots_.size();++id)
        if(p->slots_[id].size && last[id]<releases.size() && steps[id-scopes.size()].level<=last[id])releases[last[id]].push_back(id);
    for(std::size_t level=0;level<p->layers_.size();++level) {
        for(auto i:p->layers_[level]) if(!p->instructions_[i].skip) {
            auto& slot=p->slots_[scopes.size()+i];
            const auto offset=allocator->reserve(slot.size);if(!offset)return {};
            slot.offset=*offset;p->cells_=allocator->cells();
        }
        // Release only after every output in the layer has been allocated.
        for(auto id:releases[level])allocator->release(p->slots_[id].offset,p->slots_[id].size);
    }
    return p;
}
std::optional<std::vector<AdaptiveFactor>> DenseProgram::execute(const std::vector<AdaptiveFactor>& factors,const RepresentationPolicy& policy,ExecutionStats* stats) const {
    if(stats)*stats={};
    if(factors.size()!=inputs_) throw std::invalid_argument("dense program input count mismatch");
    for(std::size_t i=0;i<inputs_;++i)
        if(factors[i].variables()!=scopes_[i] || factors[i].units()<slots_[i].size/2) return {};
    return optimization::dense_execution(policy.optimizations).execute({*this,factors,policy,stats});
}
}
