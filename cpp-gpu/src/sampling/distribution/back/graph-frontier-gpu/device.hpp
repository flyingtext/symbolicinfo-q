#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <webgpu/webgpu.hpp>
#include <webgpu/webgpu-raii.hpp>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <list>
#include "carrier/common/execution/workspace_budget.hpp"
namespace carrier::optimization {
struct FrontierDevicePlan {
    std::shared_ptr<const FrontierComputePlan> owner;
    wgpu::raii::Buffer metadata,coefficients;
};
struct FrontierReadback {
    // Declared first so the reservation outlives every owned GPU buffer.
    WorkspaceBudget::Reservation lease;
    std::shared_ptr<FrontierDevicePlan> plan;
    wgpu::raii::Buffer random,work,branches,keys,staging,params;
    struct Mapping {
        std::atomic<bool> done=false;
        WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;
        std::mutex mutex;
        std::condition_variable ready;
    };
    std::shared_ptr<Mapping> mapping=std::make_shared<Mapping>();
    std::size_t bytes=0,random_bytes=0,scratch_bytes=0;
    optimization::Policy policy;
};
class ResidentGpuFrontier final : public StageAction<Semantic::distribution,Engine::sampling> {
public:
 template<class Context>
 static std::shared_ptr<FrontierReadback> submit(Context& context,ComputeStatistics& stats,const char* shader_source,
     std::shared_ptr<const FrontierComputePlan> plan,std::span<const std::uint32_t> random,std::uint32_t shots,bool indexed,
     std::shared_ptr<FrontierReadback> pending) {
    auto& device=context.device;auto& queue=context.queue;context.check();
    if(!context.frontier_pipeline) {
        wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(shader_source);
        wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
        wgpu::raii::ShaderModule shader=device->createShaderModule(sd);context.check();
        wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;pd.compute.entryPoint=wgpu::StringView("main");
        context.frontier_pipeline=device->createComputePipeline(pd);context.check();
    }
    const std::uint64_t scratch=std::uint64_t(plan->metadata[2])*shots*sizeof(Complex);
    const std::size_t stride=(plan->metadata[0]+31)/32+1,kb=std::size_t(shots)*stride*4;
    if(scratch>context.storage_limit || random.size_bytes()>context.storage_limit || kb>context.storage_limit)
        throw GpuUnavailable("GPU frontier wave exceeds device buffer capacity");
    const bool reuse=bool(pending->staging);
    pending->bytes=kb;pending->random_bytes=random.size_bytes();pending->scratch_bytes=scratch;
    pending->policy=plan->optimizations;pending->plan.reset();
    pending->mapping=std::make_shared<FrontierReadback::Mapping>();
    for(auto it=context.frontier_plans.begin();it!=context.frontier_plans.end();++it)if((*it)->owner==plan || ((*it)->owner->optimizations==plan->optimizations &&
        (*it)->owner->metadata==plan->metadata && (*it)->owner->coefficients==plan->coefficients)) {
        pending->plan=*it;context.frontier_plans.splice(context.frontier_plans.end(),context.frontier_plans,it);++stats.frontier_plan_hits;break;
    }
    if(!pending->plan) {
        auto prepared=std::make_shared<FrontierDevicePlan>();prepared->owner=plan;
        auto metadata=plan->metadata;metadata.resize(16384);
        prepared->metadata=context.buffer(metadata.size()*4,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);
        prepared->coefficients=context.buffer(plan->coefficients.size()*sizeof(Complex),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
        queue->writeBuffer(*prepared->metadata,0,metadata.data(),metadata.size()*4);
        queue->writeBuffer(*prepared->coefficients,0,plan->coefficients.data(),plan->coefficients.size()*sizeof(Complex));
        stats.upload_bytes+=metadata.size()*4+plan->coefficients.size()*sizeof(Complex);
        pending->plan=prepared;context.frontier_plans.push_back(std::move(prepared));
        if(context.frontier_plans.size()>4)context.frontier_plans.pop_front();
        ++stats.frontier_plan_builds;
    }
    if(!reuse) {
    pending->random=context.buffer(random.size_bytes(),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
    pending->work=context.buffer(scratch,wgpu::BufferUsage::Storage);
    pending->branches=context.buffer(scratch,wgpu::BufferUsage::Storage);
    pending->keys=context.buffer(kb,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);
    pending->staging=context.buffer(kb,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
    pending->params=context.buffer(16,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);
    ++stats.frontier_buffer_builds;
    } else ++stats.frontier_buffer_hits;
    const std::array<std::uint32_t,4> params{shots,std::uint32_t(indexed),std::uint32_t(stride),0};
    queue->writeBuffer(*pending->random,0,random.data(),random.size_bytes());queue->writeBuffer(*pending->params,0,params.data(),16);
    stats.upload_bytes+=random.size_bytes()+16;
    wgpu::BindGroupEntry entries[7];for(auto& e:entries)e=wgpu::Default;
    const wgpu::Buffer buffers[]{*pending->plan->metadata,*pending->plan->coefficients,*pending->random,*pending->work,*pending->branches,*pending->keys,*pending->params};
    const std::uint64_t sizes[]{65536,plan->coefficients.size()*sizeof(Complex),random.size_bytes(),scratch,scratch,kb,16};
    for(unsigned i=0;i<7;++i){entries[i].binding=i;entries[i].buffer=buffers[i];entries[i].size=sizes[i];}
    wgpu::raii::BindGroupLayout layout=context.frontier_pipeline->getBindGroupLayout(0);
    wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*layout;bd.entryCount=7;bd.entries=entries;
    wgpu::raii::BindGroup bindings=device->createBindGroup(bd);
    wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(ed);
    wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
    pass->setPipeline(*context.frontier_pipeline);pass->setBindGroup(0,*bindings,0,nullptr);
    const auto x=std::min(shots,context.phase_dispatch_limit);pass->dispatchWorkgroups(x,(shots+x-1)/x,1);pass->end();
    encoder->copyBufferToBuffer(*pending->keys,0,*pending->staging,0,kb);
    wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);
    auto raw=*command;queue->submit(1,&raw);context.check();
    wgpu::BufferMapCallbackInfo callback=wgpu::Default;callback.mode=wgpu::CallbackMode::AllowSpontaneous;
    callback.userdata1=new std::shared_ptr<FrontierReadback::Mapping>(pending->mapping);
    callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
        std::unique_ptr<std::shared_ptr<FrontierReadback::Mapping>> owner(static_cast<std::shared_ptr<FrontierReadback::Mapping>*>(data));
        auto& mapping=**owner;mapping.status=status;mapping.done.store(true,std::memory_order_release);mapping.ready.notify_all();
    };
    pending->staging->mapAsync(wgpu::MapMode::Read,0,kb,callback);
    ++stats.dispatches;stats.jobs+=shots;++stats.frontier_batches;stats.frontier_shots+=shots;
    return pending;
 }
};
}
