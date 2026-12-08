#pragma once
#include "sampling/distribution/back/gpu-sampling-table/strategy.hpp"
#include "sampling/individual/back/gpu-histogram/strategy.hpp"
#include <webgpu/webgpu.hpp>
#include <webgpu/webgpu-raii.hpp>
#include <atomic>
#include <memory>
namespace carrier::optimization {
class ResidentGpuSamplingTable final : public StageAction<Semantic::distribution,Engine::sampling> {
public:
 template<class Context,class Wait>
 static std::vector<std::uint32_t> execute(Context& context,ComputeStatistics& stats,const char* sampling_shader,std::uint32_t qubits,std::span<const std::uint32_t> topology,std::span<const Real> probabilities,std::span<const Real> random,std::uint32_t shots,bool indexed_draws,std::optional<std::uint64_t> seed,bool histogram,Policy policy,std::span<const std::uint32_t> shot_seeds,Wait wait){
  auto& device=context.device;auto& queue=context.queue;const auto storage_limit=context.storage_limit;
  auto check=[&]{context.check();};auto buffer=[&](auto bytes,auto usage){return context.buffer(bytes,usage);};
  auto& sampling_compact_pipeline=context.sampling_compact_pipeline;
  auto& sampling_counts=context.sampling_counts;
  auto& sampling_counts_capacity=context.sampling_counts_capacity;
  auto& sampling_histogram_pipeline=context.sampling_histogram_pipeline;
  auto& sampling_k_capacity=context.sampling_k_capacity;
  auto& sampling_keys=context.sampling_keys;
  auto& sampling_layout=context.sampling_layout;
  auto& sampling_owners=context.sampling_owners;
  auto& sampling_owners_capacity=context.sampling_owners_capacity;
  auto& sampling_p_capacity=context.sampling_p_capacity;
  auto& sampling_packed=context.sampling_packed;
  auto& sampling_packed_capacity=context.sampling_packed_capacity;
  auto& sampling_pipeline=context.sampling_pipeline;
  auto& sampling_previous_p=context.sampling_previous_p;
  auto& sampling_previous_t=context.sampling_previous_t;
  auto& sampling_probabilities=context.sampling_probabilities;
  auto& sampling_r_capacity=context.sampling_r_capacity;
  auto& sampling_random=context.sampling_random;
  auto& sampling_staging=context.sampling_staging;
  auto& sampling_t_capacity=context.sampling_t_capacity;
  auto& sampling_topology=context.sampling_topology;

        check();
        if(!sampling_pipeline) {
            wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(sampling_shader);
            wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
            wgpu::raii::ShaderModule shader=device->createShaderModule(sd);check();
            wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;pd.compute.entryPoint=wgpu::StringView("main");
            sampling_pipeline=device->createComputePipeline(pd);check();sampling_layout=sampling_pipeline->getBindGroupLayout(0);
        }
        const optimization::GpuHistogram histogram_strategy(policy,histogram,shots);
        const auto compact_histogram=histogram_strategy.compact;const auto slots=histogram_strategy.slots;
        if(compact_histogram && !sampling_histogram_pipeline) {
            wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(sampling_shader);
            wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
            wgpu::raii::ShaderModule shader=device->createShaderModule(sd);check();
            wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;
            pd.compute.entryPoint=wgpu::StringView("histogram");sampling_histogram_pipeline=device->createComputePipeline(pd);check();
            pd.compute.entryPoint=wgpu::StringView("compact");sampling_compact_pipeline=device->createComputePipeline(pd);check();
            context.sampling_histogram_layout=sampling_histogram_pipeline->getBindGroupLayout(0);
            context.sampling_compact_layout=sampling_compact_pipeline->getBindGroupLayout(0);
        }
        // Component cursors are valid only for a nested prefix within each
        // probability-tree offset. Arbitrary low-level topologies keep lookup.
        std::map<std::uint32_t,std::size_t> components;
        std::vector<std::vector<std::uint32_t>> previous;
        std::vector<std::uint32_t> owners(qubits);
        bool cursor=true;
        for(std::size_t bit=qubits;bit-->0;) {
            auto [it,inserted]=components.emplace(topology[bit*3],components.size());
            if(inserted)previous.emplace_back();
            const auto c=it->second;owners[bit]=c;
            const auto depth=topology[bit*3+1],start=topology[bit*3+2];
            cursor=cursor && depth==previous[c].size();
            if(cursor)for(std::size_t i=0;i<depth;++i)cursor=cursor && topology[start+i]==previous[c][i];
            previous[c].push_back(bit);
        }
        const auto cursor_bytes=std::size_t(shots)*components.size()*4;
        cursor=cursor && cursor_bytes<=std::min<std::size_t>(storage_limit,4*1024*1024);
        std::vector<std::uint32_t> meta{qubits,shots};meta.insert(meta.end(),topology.begin(),topology.end());meta.insert(meta.end(),owners.begin(),owners.end());meta.push_back(std::uint32_t(components.size()));meta.push_back(std::uint32_t(seed.value_or(0)));meta.push_back(std::uint32_t(seed.value_or(0)>>32));meta.push_back(slots);meta.push_back(std::uint32_t(indexed_draws) | (seed?2u:0u) | (!shot_seeds.empty()?4u:0u) | (cursor?8u:0u));
        const auto pb=probabilities.size_bytes(),tb=meta.size()*4,rb=seed?std::size_t(4):!shot_seeds.empty()?shot_seeds.size_bytes():random.size_bytes();
        const auto count=std::size_t(shots)*((qubits+31)/32+1),kb=count*4;
        // Reject an unsupported individual buffer before changing cached capacities.
        if(pb>storage_limit || tb>storage_limit || rb>storage_limit || kb>storage_limit ||
           (compact_histogram && (std::uint64_t(slots)*4>storage_limit || kb+4>storage_limit)))
            throw GpuUnavailable("GPU sampling buffers exceed device storage binding size");
        const auto reserve=[&](wgpu::raii::Buffer& storage,std::size_t& capacity,std::size_t bytes,wgpu::BufferUsage usage) {
            if(bytes<=capacity) return false;
            context.sampling_bindings.reset();context.sampling_histogram_bindings.reset();context.sampling_compact_bindings.reset();
            storage=wgpu::raii::Buffer{};capacity=bytes;storage=buffer(capacity,usage);return true;
        };
        if(reserve(sampling_probabilities,sampling_p_capacity,pb,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst)) sampling_previous_p.clear();
        if(reserve(sampling_topology,sampling_t_capacity,tb,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst)) sampling_previous_t.clear();
        reserve(sampling_random,sampling_r_capacity,rb,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
        if(reserve(sampling_keys,sampling_k_capacity,kb,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc)) {
            sampling_staging=wgpu::raii::Buffer{};
            sampling_staging=buffer(sampling_k_capacity+4,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
        }
        if(sampling_previous_p.size()!=probabilities.size() || !std::equal(probabilities.begin(),probabilities.end(),sampling_previous_p.begin())) {
            queue->writeBuffer(*sampling_probabilities,0,probabilities.data(),pb);stats.upload_bytes+=pb;
            sampling_previous_p.assign(probabilities.begin(),probabilities.end());
        }
        if(sampling_previous_t!=meta) {
            queue->writeBuffer(*sampling_topology,0,meta.data(),tb);stats.upload_bytes+=tb;sampling_previous_t=meta;
        }
        if(!seed) {queue->writeBuffer(*sampling_random,0,shot_seeds.empty()?static_cast<const void*>(random.data()):static_cast<const void*>(shot_seeds.data()),rb);stats.upload_bytes+=rb;}
        // A small outcome space has a strict payload bound. Read it together
        // with its count, avoiding the count-dependent second submission.
        const auto bounded_records=qubits<32?std::min<std::uint64_t>(shots,std::uint64_t(1)<<qubits):std::uint64_t(shots);
        const auto bounded_bytes=4+bounded_records*((qubits+31)/32+1)*4;
        const bool single_read=compact_histogram && bounded_bytes<=64*1024;
        // Read a small prefix with the count even for a large outcome space.
        // Sparse histograms often fit; dense ones transfer only the remaining suffix.
        const auto prefix_bytes=single_read?bounded_bytes:std::min<std::uint64_t>(bounded_bytes,4+8*((qubits+31)/32+1)*4);
        if(compact_histogram) {
            reserve(sampling_owners,sampling_owners_capacity,slots*4,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
            reserve(sampling_counts,sampling_counts_capacity,shots*4,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
            reserve(sampling_packed,sampling_packed_capacity,kb+4,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst|wgpu::BufferUsage::CopySrc);
        }
        reserve(context.sampling_cursors,context.sampling_cursors_capacity,cursor?cursor_bytes:std::size_t(4),wgpu::BufferUsage::Storage);
        wgpu::BindGroupEntry entries[5];for(auto& e:entries)e=wgpu::Default;
        entries[0].binding=0;entries[0].buffer=*sampling_probabilities;entries[0].size=pb;
        entries[1].binding=1;entries[1].buffer=*sampling_topology;entries[1].size=tb;
        entries[2].binding=2;entries[2].buffer=*sampling_random;entries[2].size=rb;
        entries[3].binding=3;entries[3].buffer=*sampling_keys;entries[3].size=kb;
        entries[4].binding=7;entries[4].buffer=*context.sampling_cursors;entries[4].size=cursor?cursor_bytes:std::size_t(4);
        auto& bindings=context.sampling_bindings.get(*device,*sampling_layout,entries);
        wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(ed);
        wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
        pass->setPipeline(*sampling_pipeline);pass->setBindGroup(0,*bindings,0,nullptr);pass->dispatchWorkgroups(std::min(65535u,(shots-1)/64+1),1,((shots-1)/64+1+65534)/65535);pass->end();
        if(compact_histogram) {
            encoder->clearBuffer(*sampling_owners,0,slots*4);
            encoder->clearBuffer(*sampling_counts,0,shots*4);
            encoder->clearBuffer(*sampling_packed,0,4);
            auto dispatch=[&](wgpu::raii::ComputePipeline& pipeline,bool compact) {
                std::vector<wgpu::BindGroupEntry> entries;
                auto add=[&](std::uint32_t binding,wgpu::Buffer buffer,std::size_t bytes) {
                    wgpu::BindGroupEntry e=wgpu::Default;e.binding=binding;e.buffer=buffer;e.size=bytes;entries.push_back(e);
                };
                add(1,*sampling_topology,tb);add(3,*sampling_keys,kb);
                if(!compact) add(4,*sampling_owners,slots*4);
                add(5,*sampling_counts,shots*4);
                if(compact) add(6,*sampling_packed,kb+4);
                auto& layout=compact?context.sampling_compact_layout:context.sampling_histogram_layout;
                auto& cache=compact?context.sampling_compact_bindings:context.sampling_histogram_bindings;
                auto& group=cache.get(*device,*layout,entries);
                wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
                pass->setPipeline(*pipeline);pass->setBindGroup(0,*group,0,nullptr);pass->dispatchWorkgroups(std::min(65535u,(shots-1)/64+1),1,((shots-1)/64+1+65534)/65535);pass->end();
            };
            dispatch(sampling_histogram_pipeline,false);dispatch(sampling_compact_pipeline,true);
            encoder->copyBufferToBuffer(*sampling_packed,0,*sampling_staging,0,prefix_bytes);
        } else encoder->copyBufferToBuffer(*sampling_keys,0,*sampling_staging,0,kb);
        wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);
        auto raw=*command;queue->submit(1,&raw);check();
        auto read=[&](std::size_t bytes) {
            struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;};
            auto mapping=std::make_shared<Mapping>();wgpu::BufferMapCallbackInfo callback=wgpu::Default;
            callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Mapping>(mapping);
            callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
                std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
                (**owner).status=status;(**owner).done.store(true,std::memory_order_release);
            };
            sampling_staging->mapAsync(wgpu::MapMode::Read,0,bytes,callback);wait([&]{return mapping->done.load(std::memory_order_acquire);});
            if(!mapping->done.load(std::memory_order_acquire) || mapping->status!=WGPUMapAsyncStatus_Success)
                throw std::runtime_error("WebGPU sampling readback failed");
            std::vector<std::uint32_t> result(bytes/4);
            std::copy_n(static_cast<const std::uint32_t*>(sampling_staging->getConstMappedRange(0,bytes)),result.size(),result.begin());
            sampling_staging->unmap();check();stats.download_bytes+=bytes;return result;
        };
        auto result=read(compact_histogram?(prefix_bytes):kb);
        stats.dispatches+=compact_histogram?3:1;stats.jobs+=shots;
        if(compact_histogram) {
            const auto bytes=optimization::GpuHistogram::packed_bytes(result[0],shots,qubits);
            if(bytes+4<=prefix_bytes) {
                result.erase(result.begin());result.resize(bytes/4);return result;
            }
            wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder copy=device->createCommandEncoder(ed);
            const auto remaining=bytes+4-prefix_bytes;
            copy->copyBufferToBuffer(*sampling_packed,prefix_bytes,*sampling_staging,0,remaining);
            wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=copy->finish(cd);
            auto raw=*command;queue->submit(1,&raw);check();
            result.erase(result.begin());auto tail=read(remaining);result.insert(result.end(),tail.begin(),tail.end());
        } else if(histogram) optimization::GpuHistogram::unit_counts(result,qubits);
        return result;
 }
};
}
