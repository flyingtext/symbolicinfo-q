#pragma once
#include "carrier/common/execution/compute_backend.hpp"
namespace carrier::optimization {
template<class Context,class Buffers>
void renew_phase_layer(Context& context,Buffers& arena,Buffers& spectrum,std::size_t bytes,bool needs_spectrum,ComputeStatistics& stats){
    Buffers next;next.reserve(arena.size());
    wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=context.device->createCommandEncoder(ed);
    for(auto& source:arena){
        next.push_back(context.buffer(bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc|wgpu::BufferUsage::CopyDst));
        encoder->copyBufferToBuffer(*source,0,*next.back(),0,bytes);
    }
    wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);auto raw=*command;context.queue->submit(1,&raw);context.check();
    arena.swap(next);spectrum.clear();
    if(needs_spectrum)for(std::size_t c=0;c<arena.size();++c){spectrum.push_back(context.buffer(bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst));++stats.phase_spectrum_allocations;}
    ++stats.phase_layer_copies;
}
}
