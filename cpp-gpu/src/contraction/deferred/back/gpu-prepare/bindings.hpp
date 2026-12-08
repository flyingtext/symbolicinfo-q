#pragma once
#include <webgpu/webgpu.hpp>
#include <array>
namespace carrier::optimization {
inline wgpu::BindGroup make_gpu_bindings(wgpu::Device device,wgpu::BindGroupLayout layout,const std::array<wgpu::Buffer,7>& buffers,const std::array<std::size_t,7>& sizes){
 wgpu::BindGroupEntry entries[7];for(auto& e:entries)e=wgpu::Default;
 for(std::uint32_t i=0;i<7;++i){entries[i].binding=i;entries[i].buffer=buffers[i];entries[i].size=sizes[i];}
 wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=layout;bd.entries=entries;bd.entryCount=7;return device.createBindGroup(bd);
}
}
