#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <algorithm>
#include <atomic>
#include <memory>
#include "contraction/individual/back/phase-cooperative/strategy.hpp"
namespace carrier::optimization {
template<class Context,class Snapshot,class Enabled,class Wait>
std::vector<Complex> gather_phase(Context& context,const Snapshot& snapshot,std::span<const std::uint32_t> keys,ComputeStatistics& stats,Enabled enabled,const char* phase_gather_shader,Wait wait){

        bool fused=snapshot.state.size()<=4 && enabled("CARRIER_PHASE_GATHER_FUSED");
        const auto suffix_matrices=std::span(snapshot.layers.back().output).last(snapshot.deferred_axes);
        const bool cooperative=phase_cooperative(snapshot.optimizations,enabled("CARRIER_PHASE_COOPERATIVE_GATHER")).execute({fused,snapshot.deferred_axes,suffix_matrices});
        auto pipelines=context.phase_gather_pipelines.get(context,phase_gather_shader,snapshot.deferred_axes,fused,cooperative,snapshot.optimizations);
        auto& phase_gather_pipeline=pipelines.gather;auto& phase_reduce_pipeline=pipelines.reduce;auto& phase_fused_pipeline=pipelines.fused;
        bool reuse=true;
        if(const char* value=std::getenv("CARRIER_PHASE_GATHER_REUSE")) reuse=std::string_view(value)!="0";
        auto scratch=[&](unsigned index,std::size_t bytes,wgpu::BufferUsage usage)->wgpu::raii::Buffer& {
            return context.phase_gather_scratch.acquire(index,bytes,context.storage_limit,snapshot.optimizations,reuse,[&](std::size_t allocated){
                auto result=context.buffer(allocated,usage);++stats.phase_gather_allocations;return result;
            });
        };
        const auto width=snapshot.input.size(),suffix=std::size_t(1)<<snapshot.deferred_axes;
        const auto mask=(std::uint32_t(1)<<(width-snapshot.deferred_axes))-1;
        const auto window=std::min<std::size_t>(8*1024*1024,context.storage_limit)/sizeof(Complex)/suffix;
        std::vector<Complex> result(keys.size());
        for(std::size_t first=0;first<keys.size();first+=window) {
            const auto count=std::min(window,keys.size()-first),expanded=count*suffix;
            using Request=std::array<std::uint32_t,2>;
            std::vector<std::vector<Request>> by_chunk(snapshot.state.size());
            if(!fused) for(std::size_t i=0;i<count;++i) for(std::size_t tail=0;tail<suffix;++tail) {
                const auto key=(keys[first+i]&mask)|(tail<<(width-snapshot.deferred_axes));
                by_chunk[key/snapshot.chunk_cells].push_back({std::uint32_t(key%snapshot.chunk_cells),std::uint32_t(i*suffix+tail)});
            }
            std::vector<Request> requests;requests.reserve(fused?count:expanded+count);
            struct Batch {std::size_t chunk,begin,count;};std::vector<Batch> batches;
            for(std::size_t c=0;c<by_chunk.size();++c) if(!by_chunk[c].empty()) {
                batches.push_back({c,requests.size(),by_chunk[c].size()});
                requests.insert(requests.end(),by_chunk[c].begin(),by_chunk[c].end());
            }
            if(fused || snapshot.deferred_axes) for(std::size_t i=0;i<count;++i) requests.push_back({keys[first+i],0});
            auto& metadata=scratch(0,requests.size()*sizeof(Request),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
            auto& gathered=context.phase_gather_scratch.resource(1);
            if(!fused) scratch(1,expanded*sizeof(Complex),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);
            auto& reduced=scratch(2,count*sizeof(Complex),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);
            const auto steps=fused?1:batches.size()+bool(snapshot.deferred_axes);
            std::vector<std::uint32_t> uniforms(steps*64);
            for(std::size_t i=0;i<batches.size();++i) {uniforms[i*64]=batches[i].begin;uniforms[i*64+1]=batches[i].count;}
            if(fused) {uniforms[0]=snapshot.chunk_cells;uniforms[1]=count;uniforms[2]=width;uniforms[3]=snapshot.deferred_axes;}
            else if(snapshot.deferred_axes) {
                auto* u=uniforms.data()+batches.size()*64;u[0]=expanded;u[1]=count;u[2]=width;u[3]=snapshot.deferred_axes;
            }
            auto& params=scratch(3,uniforms.size()*4,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);
            std::vector<Complex> local;
            for(std::size_t q=width-snapshot.deferred_axes;q<width;++q) {
                const auto& m=snapshot.layers.back().output[q];local.insert(local.end(),m.begin(),m.end());
            }
            if(cooperative) append_cooperative_weights(local,suffix_matrices.front(),snapshot.deferred_axes);
            if(local.empty()) local.resize(1);
            auto& matrices=scratch(4,local.size()*sizeof(Complex),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
            context.queue->writeBuffer(*metadata,0,requests.data(),requests.size()*sizeof(Request));
            context.queue->writeBuffer(*params,0,uniforms.data(),uniforms.size()*4);
            context.queue->writeBuffer(*matrices,0,local.data(),local.size()*sizeof(Complex));
            const auto read_bytes=count*sizeof(Complex);
            auto& phase_readback=context.phase_readback_buffer.acquire(read_bytes,snapshot.optimizations,[&](std::size_t bytes){
                auto result=context.buffer(bytes,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
                ++stats.phase_readback_allocations;return result;
            });
            wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=context.device->createCommandEncoder(ed);
            for(std::size_t i=0;i<steps;++i) {
                const bool reduce=!fused && i==batches.size();auto& pipeline=fused?phase_fused_pipeline:(reduce?phase_reduce_pipeline:phase_gather_pipeline);
                wgpu::raii::BindGroupLayout layout=pipeline->getBindGroupLayout(0);
                wgpu::BindGroupEntry entries[8];for(auto& e:entries) e=wgpu::Default;
                for(unsigned j=0;j<8;++j) entries[j].binding=j;
                entries[0].buffer=fused?*snapshot.state[0]:(reduce?*gathered:*snapshot.state[batches[i].chunk]);
                entries[0].size=(reduce?expanded:snapshot.chunk_cells)*sizeof(Complex);
                entries[1].buffer=*metadata;entries[1].size=requests.size()*sizeof(Request);
                entries[2].buffer=fused || reduce?*reduced:*gathered;entries[2].size=(fused || reduce?count:expanded)*sizeof(Complex);
                entries[3].buffer=*params;entries[3].offset=i*256;entries[3].size=16;
                entries[4].buffer=*matrices;entries[4].size=local.size()*sizeof(Complex);
                wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*layout;bd.entryCount=fused?8:(reduce?5:4);bd.entries=entries;
                if(fused) for(unsigned j=1;j<4;++j) {entries[4+j].buffer=*snapshot.state[j%snapshot.state.size()];entries[4+j].size=snapshot.chunk_cells*sizeof(Complex);}
                wgpu::raii::BindGroup bindings=context.device->createBindGroup(bd);
                wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
                pass->setPipeline(*pipeline);pass->setBindGroup(0,*bindings,0,nullptr);
                const auto groups=cooperative?count:((fused || reduce?count:batches[i].count)+63)/64;const auto x=context.phase_grid_x(groups,snapshot.optimizations);
                pass->dispatchWorkgroups(x,(groups+x-1)/x,1);pass->end();
            }
            encoder->copyBufferToBuffer(fused || snapshot.deferred_axes?*reduced:*gathered,0,*phase_readback,0,read_bytes);
            wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);
            auto raw=*command;context.queue->submit(1,&raw);context.check();
            struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;};
            auto mapping=std::make_shared<Mapping>();wgpu::BufferMapCallbackInfo callback=wgpu::Default;
            callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Mapping>(mapping);
            callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
                std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
                (**owner).status=status;(**owner).done.store(true,std::memory_order_release);
            };
            phase_readback->mapAsync(wgpu::MapMode::Read,0,read_bytes,callback);wait([&]{return mapping->done.load(std::memory_order_acquire);});
            if(!mapping->done.load(std::memory_order_acquire) || mapping->status!=WGPUMapAsyncStatus_Success)
                throw std::runtime_error("WebGPU phase gather readback failed");
            std::copy_n(static_cast<const Complex*>(phase_readback->getConstMappedRange(0,read_bytes)),count,result.begin()+first);
            phase_readback->unmap();context.check();
            stats.dispatches+=steps;stats.upload_bytes+=requests.size()*sizeof(Request)+uniforms.size()*4+local.size()*sizeof(Complex);
            stats.download_bytes+=read_bytes;
        }
        return result;
}
}
