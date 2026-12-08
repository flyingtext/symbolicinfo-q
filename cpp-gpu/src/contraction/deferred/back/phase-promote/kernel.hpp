#pragma once
#include "contraction/deferred/back/rx-arithmetic/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <algorithm>
#include <bit>
namespace carrier::optimization {
template<class Context,class Snapshot>
void complete_phase_snapshot(Context& context,Snapshot& snapshot,unsigned remaining_axes,ComputeStatistics& statistics) {
        const auto width=snapshot.input.size(),cells=snapshot.chunk_cells;
        const std::size_t chunk_bits=std::bit_width(cells)-1;
        const auto bytes=cells*sizeof(Complex);
        std::vector<Complex> local(width*6+2);
        std::uint32_t rx_mask=0;
        for(std::size_t q=0;q<width;++q) {
            const auto& m=snapshot.layers.back().output[q];
            std::copy(m.begin(),m.end(),local.begin()+q*6+2);
            if(optimization::rx_kernel(snapshot.optimizations).accepts(m)) rx_mask|=1u<<q;
        }
        struct Step {std::size_t chunk,peer,axis;};
        std::vector<Step> steps;
        for(std::size_t q=width-snapshot.deferred_axes;q<width-remaining_axes;++q)
            for(std::size_t c=0;c<snapshot.state.size();++c) {
                const auto peer=q<chunk_bits?c:c^(std::size_t(1)<<(q-chunk_bits));
                if(peer>=c) steps.push_back({c,peer,q});
            }
        auto matrices=context.buffer(local.size()*sizeof(Complex),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
        auto params=context.buffer(steps.size()*256,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);
        auto dummy=context.buffer(8,wgpu::BufferUsage::Storage);
        auto dummy_peer=context.buffer(8,wgpu::BufferUsage::Storage);
        auto dummy_state=context.buffer(8,wgpu::BufferUsage::Storage);
        std::vector<std::uint32_t> uniforms(steps.size()*64);
        for(std::size_t i=0;i<steps.size();++i) {
            const auto& step=steps[i];auto* u=uniforms.data()+i*64;
            u[0]=cells;u[1]=width;u[2]=step.axis;u[3]=step.chunk==step.peer?2:7;u[7]=rx_mask;
        }
        context.queue->writeBuffer(*matrices,0,local.data(),local.size()*sizeof(Complex));
        context.queue->writeBuffer(*params,0,uniforms.data(),uniforms.size()*4);
        wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=context.device->createCommandEncoder(ed);
        for(std::size_t i=0;i<steps.size();++i) {
            const auto& step=steps[i];const bool cross=step.chunk!=step.peer;
            wgpu::BindGroupEntry e[6];for(auto& entry:e) entry=wgpu::Default;
            for(unsigned j=0;j<6;++j) e[j].binding=j;
            e[0].buffer=*snapshot.state[step.chunk];e[0].size=bytes;
            e[1].buffer=*matrices;e[1].size=local.size()*sizeof(Complex);
            e[2].buffer=*params;e[2].offset=0;e[2].size=48;
            e[3].buffer=*dummy;e[3].size=8;
            e[4].buffer=cross?*snapshot.state[step.peer]:*dummy_state;e[4].size=cross?bytes:8;
            e[5].buffer=*dummy_peer;e[5].size=8;
            wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*context.phase_layout;bd.entryCount=6;bd.entries=e;
            wgpu::raii::BindGroup bindings=context.device->createBindGroup(bd);
            wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
            const auto dynamic=std::uint32_t(i*256);pass->setPipeline(*context.phase_pipeline);pass->setBindGroup(0,*bindings,1,&dynamic);
            const auto groups=((cross?cells:cells/2)+63)/64,x=context.phase_grid_x(groups,snapshot.optimizations);
            pass->dispatchWorkgroups(x,(groups+x-1)/x,1);pass->end();
        }
        wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);
        context.check();auto raw=*command;context.queue->submit(1,&raw);context.check();
        statistics.dispatches+=steps.size();statistics.upload_bytes+=local.size()*sizeof(Complex)+uniforms.size()*4;
        snapshot.deferred_axes=remaining_axes;
}
}
