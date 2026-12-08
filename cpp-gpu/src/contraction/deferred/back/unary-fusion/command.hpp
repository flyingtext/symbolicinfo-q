#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include <algorithm>
#include <cmath>
namespace carrier::optimization {
struct FusionRequest {
    std::size_t input_count;
    const std::vector<std::vector<std::size_t>>& inputs;
    const std::vector<std::size_t>& outputs;
    const std::vector<std::size_t>& sizes;
};
struct FusionPlan {std::size_t node_count;std::vector<unsigned char> skip;std::vector<std::size_t> producer;};
using FusionCommand=Strategy<Semantic::deferred,Engine::contraction,FusionRequest,FusionPlan>;
class SeparateReductions final : public FusionCommand {
public:
    FusionPlan execute(FusionRequest r) const override {return {r.sizes.size(),std::vector<unsigned char>(r.inputs.size()),std::vector<std::size_t>(r.inputs.size(),r.sizes.size())};}
};
class FuseSingleConsumer final : public FusionCommand {
public:
    FusionPlan execute(FusionRequest r) const override {
        auto plan=SeparateReductions{}.execute(r);std::vector<std::size_t> uses(plan.node_count);
        for(const auto& inputs:r.inputs)for(auto input:inputs)++uses.at(input);
        for(auto output:r.outputs)++uses.at(output);
        for(std::size_t i=1;i<r.inputs.size();++i) {
            const auto previous=r.input_count+i-1;const auto& inputs=r.inputs[i];
            if(!plan.skip[i-1] && plan.producer[i-1]==plan.node_count && inputs.size()==1 &&
               inputs[0]==previous && uses.at(previous)==1 && r.sizes.at(previous)<=4096) {
                plan.skip[i-1]=1;plan.producer[i]=i-1;
            }
        }
        return plan;
    }
};
inline FusionPlan fusion_plan(FusionRequest request,const Policy& policy) {
    if(!policy.enabled("0158"))return SeparateReductions{}.execute(request);
    return FuseSingleConsumer{}.execute(request);
}
template<class Instructions,class Slots> void apply_dense_fusion(const FusionPlan& plan,Instructions& instructions,Slots& slots,std::size_t input_count,std::size_t& fused) {
    for(std::size_t i=0;i<instructions.size();++i)if(plan.producer[i]!=plan.node_count) {
        const auto previous=plan.producer[i];auto& current=instructions[i];auto& source=instructions[previous];
        current.producer=source.kernel;current.inputs=source.inputs;
        source.skip=true;slots[input_count+previous].size=0;++fused;
    }
}
template<class Steps> void extend_fused_lifetimes(const FusionPlan& plan,const Steps& steps,std::size_t input_count,std::vector<std::size_t>& last) {
    for(std::size_t i=0;i<steps.size();++i)if(plan.producer[i]!=plan.node_count)
        for(auto input:steps[plan.producer[i]].inputs)last[input]=std::max(last[input],input_count+i);
}
inline TensorFacts fused_dense_reduce(const DenseKernel& consumer,const DenseKernel& producer,std::span<const std::span<const Number>> inputs,std::span<Number> output,Policy policy={}) {
    const OutputFacts collector(policy);
    TensorFacts facts;
    for(std::size_t key=0;key<output.size();++key) {
        const auto pair=consumer.source_pair(key);output[key]=producer.cell(inputs,pair[0],policy)+producer.cell(inputs,pair[1],policy);collector.write(facts,output[key]);
    }
    collector.finish(facts,output);
    return facts;
}
template<class Projection,class Cell,class Seed,std::size_t Width>
auto fused_lane_value(std::size_t key,std::size_t mask,std::size_t axis,std::size_t lanes,const Projection& projection,Cell cell,Seed seed,std::array<Real,Width>& largest) {
    const auto low=(key&mask)|((key&~mask)<<1),high=low|axis;
    auto a=seed(cell(projection.at(low)));const auto b=seed(cell(projection.at(high)));
    for(std::size_t lane=0;lane<lanes;++lane) {
        largest[lane]=std::max({largest[lane],std::abs(a.real[lane]),std::abs(a.imag[lane]),std::abs(b.real[lane]),std::abs(b.imag[lane])});
        a.real[lane]+=b.real[lane];a.imag[lane]+=b.imag[lane];
    }
    return a;
}
template<std::size_t Width> bool safe_fused_scale(const std::array<Real,Width>& largest,std::size_t lanes) {
    for(std::size_t lane=0;lane<lanes;++lane) {
        const auto x=largest[lane];if(!std::isfinite(x) || (x!=0 && (std::ilogb(x)<-16 || std::ilogb(x)>16)))return false;
    }
    return true;
}
}
