#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <webgpu/webgpu.hpp>
#include <webgpu/webgpu-raii.hpp>
#include <atomic>
#include <condition_variable>
#include <mutex>
namespace carrier::webgpu_detail {
struct PrefixResult final : ObservablePrefixResult {
 wgpu::raii::Buffer input,meta,output,staging;
 wgpu::raii::BindGroup bindings;
 std::size_t capacity=0,count=0,bytes=0;
 struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;std::mutex mutex;std::condition_variable ready;};
 std::shared_ptr<Mapping> mapping;
 bool reading=false,complete=false,readback_prepared=false;
 std::vector<Real> host;
};
// Retain at most one modest workspace. Outstanding tickets own their buffers.
class PrefixExecutor {
 wgpu::raii::ComputePipeline pipeline;
 std::shared_ptr<PrefixResult> cached;
public:
 template<class Context>
 std::shared_ptr<PrefixResult> submit(Context& ctx,ComputeStatistics& stats,const char* code,std::span<const Real> z,std::span<const Real> readout,unsigned width,bool prepare_readback){
  if(!pipeline){wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(code);wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
   wgpu::raii::ShaderModule shader=ctx.device->createShaderModule(sd);wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;pd.compute.entryPoint=wgpu::StringView("main");pipeline=ctx.device->createComputePipeline(pd);ctx.check();}
  const auto bytes=(z.size_bytes()+3)&~std::size_t(3),input_bytes=z.size_bytes()*2;
  if(input_bytes>ctx.storage_limit || bytes>ctx.storage_limit)throw GpuUnavailable("observable batch exceeds GPU storage binding limit");
  auto job=cached && cached.use_count()==1 && !cached->reading?cached:std::make_shared<PrefixResult>();
  if(job->capacity<bytes){job->bindings={};job->input=ctx.buffer(bytes*2,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);job->meta=ctx.buffer(8,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);job->output=ctx.buffer(bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);job->staging=ctx.buffer(bytes,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);job->capacity=bytes;}
  if(!job->bindings){wgpu::raii::BindGroupLayout layout=pipeline->getBindGroupLayout(0);wgpu::BindGroupEntry e[3];for(auto& item:e)item=wgpu::Default;
   e[0].binding=0;e[0].buffer=*job->input;e[0].size=job->capacity*2;e[1].binding=1;e[1].buffer=*job->meta;e[1].size=8;e[2].binding=2;e[2].buffer=*job->output;e[2].size=job->capacity;
   wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*layout;bd.entryCount=3;bd.entries=e;job->bindings=ctx.device->createBindGroup(bd);}
  std::vector<Real> packed(z.begin(),z.end());packed.insert(packed.end(),readout.begin(),readout.end());const std::array<std::uint32_t,2> shape{width,std::uint32_t(z.size()/width)};
  ctx.queue->writeBuffer(*job->input,0,packed.data(),input_bytes);ctx.queue->writeBuffer(*job->meta,0,shape.data(),8);
  job->count=z.size();job->bytes=bytes;job->complete=false;job->host.clear();job->mapping.reset();job->readback_prepared=prepare_readback;
  wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=ctx.device->createCommandEncoder(ed);wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
  pass->setPipeline(*pipeline);pass->setBindGroup(0,*job->bindings,0,nullptr);auto groups=(shape[1]+63u)/64u;pass->dispatchWorkgroups(std::min(groups,65535u),(groups+65534u)/65535u,1);pass->end();
  if(prepare_readback)encoder->copyBufferToBuffer(*job->output,0,*job->staging,0,bytes);
  wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);auto raw=*command;ctx.queue->submit(1,&raw);ctx.check();
  ++stats.dispatches;stats.jobs+=shape[1];stats.upload_bytes+=input_bytes+8;if(bytes<=8*1024*1024)cached=job;return job;
 }
};
}
