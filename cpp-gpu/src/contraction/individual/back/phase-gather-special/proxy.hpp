#pragma once
#include "contraction/individual/back/phase-gather-special/strategy.hpp"
#include <array>
#include <string>
namespace carrier::optimization {
class GatherPipelineCache {
    wgpu::raii::ComputePipeline gather_,cooperative_;
    std::array<std::array<wgpu::raii::ComputePipeline,19>,2> reduce_,fused_;
public:
    struct Selection {wgpu::raii::ComputePipeline& gather;wgpu::raii::ComputePipeline& reduce;wgpu::raii::ComputePipeline& fused;};
    template<class Context> Selection get(Context& context,const char* shader_text,unsigned axes,bool fused,bool cooperative,const Policy& policy){
        auto& reduce=reduce_.at(policy.enabled("0124")).at(axes);
        auto& selected=cooperative?cooperative_:fused_.at(policy.enabled("0124")).at(axes);
        if(!gather_ || (fused?!selected:(axes && !reduce))){
            std::string code(shader_text);
            const std::string from="array<vec2<f32>,128>",to="array<vec2<f32>,"+std::to_string(gather_storage(policy).execute(axes))+">";
            for(std::size_t pos=0;!cooperative && (pos=code.find(from,pos))!=std::string::npos;pos+=to.size())code.replace(pos,from.size(),to);
            wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(code);
            wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
            wgpu::raii::ShaderModule shader=context.device->createShaderModule(sd);context.check();
            wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;
            if(!gather_){pd.compute.entryPoint=wgpu::StringView("gather");gather_=context.device->createComputePipeline(pd);context.check();}
            if(fused){pd.compute.entryPoint=wgpu::StringView(cooperative?"cooperative":"fused");selected=context.device->createComputePipeline(pd);context.check();}
            else if(axes){pd.compute.entryPoint=wgpu::StringView("reduce");reduce=context.device->createComputePipeline(pd);context.check();}
        }
        return {gather_,reduce,selected};
    }
};
}
