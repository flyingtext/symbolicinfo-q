#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <array>
#include <map>
#include <algorithm>
namespace carrier::optimization {
class PhasePipelineCache final {
 std::map<std::array<std::uint32_t,12>,wgpu::raii::ComputePipeline> entries_;
public:
 template<class Context> wgpu::raii::ComputePipeline& get(Context& context,std::span<const std::uint32_t> uniforms,const char* shader_text,ComputeStatistics& statistics) {
        std::array<std::uint32_t,12> constants;
        std::copy_n(uniforms.begin(),constants.size(),constants.begin());
        if(auto found=entries_.find(constants);found!=entries_.end()) return found->second;
        // Shader constants describe geometry and operation kinds, never phase values.
        // The bounded cache is reused across all outer assignments of a circuit.
        if(entries_.size()>=64) entries_.clear();
        constexpr std::array<const char*,12> names{"size","width","axis","mode","base","axes","uniform_input","pad","tile_bits","split","left_table","right_table"};
        std::string code(shader_text);
        for(std::size_t i=0;i<names.size();++i) {
            const auto from=std::string("p.")+names[i],to=std::to_string(constants[i])+"u";
            for(std::size_t at=0;(at=code.find(from,at))!=std::string::npos;at+=to.size()) code.replace(at,from.size(),to);
        }
        wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(code);
        wgpu::ShaderModuleDescriptor descriptor=wgpu::Default;descriptor.nextInChain=&source.chain;
        wgpu::raii::ShaderModule shader=context.device->createShaderModule(descriptor);context.check();
        wgpu::ComputePipelineDescriptor pipeline=wgpu::Default;
        pipeline.layout=*context.phase_pipeline_layout;pipeline.compute.module=*shader;pipeline.compute.entryPoint=wgpu::StringView("main");
        auto result=context.device->createComputePipeline(pipeline);context.check();++statistics.phase_specializations;
        return entries_.emplace(constants,std::move(result)).first->second;
}
};
}
