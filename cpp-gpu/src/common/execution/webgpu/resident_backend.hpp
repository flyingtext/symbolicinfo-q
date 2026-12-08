// Included in the circuit executor translation unit: shares its device and queue.
#ifdef CARRIER_WEBGPU
namespace {
struct ResidentBufferImpl final : ResidentBuffer {wgpu::raii::Buffer buffer;};
struct ResidentProgramImpl final : ResidentProgram {
    wgpu::raii::ComputePipeline pipeline;
    wgpu::raii::BindGroupLayout layout;
};
ResidentBufferImpl& resident_buffer(const std::shared_ptr<ResidentBuffer>& b) {
    auto* p=dynamic_cast<ResidentBufferImpl*>(b.get());
    if(!p) throw std::invalid_argument("invalid resident GPU buffer");
    return *p;
}
}
#endif
std::shared_ptr<ResidentBuffer> ResidentCompute::allocate(std::size_t bytes) {
#ifdef CARRIER_WEBGPU
    std::lock_guard lock(service_mutex); auto& ctx=context();
    if(!bytes || bytes%4 || bytes>ctx.storage_limit) throw std::length_error("resident buffer exceeds aligned GPU binding limit");
    auto b=std::make_shared<ResidentBufferImpl>(); b->bytes=bytes;
    b->buffer=ctx.buffer(bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc|wgpu::BufferUsage::CopyDst);ctx.check();return b;
#else
    (void)bytes;throw GpuUnavailable("WebGPU disabled at build time");
#endif
}
void ResidentCompute::upload(const std::shared_ptr<ResidentBuffer>& buffer,std::size_t offset,std::span<const std::byte> bytes) {
#ifdef CARRIER_WEBGPU
    std::lock_guard lock(service_mutex);auto& b=resident_buffer(buffer);
    if(offset%4 || bytes.size()%4 || offset>b.bytes || bytes.size()>b.bytes-offset) throw std::out_of_range("resident upload bounds");
    if(bytes.empty())return;
    context().queue->writeBuffer(*b.buffer,offset,bytes.data(),bytes.size());context().check();stats.upload_bytes+=bytes.size();
#else
    (void)buffer;(void)offset;(void)bytes;throw GpuUnavailable("WebGPU disabled at build time");
#endif
}
std::shared_ptr<ResidentProgram> ResidentCompute::program(const std::string& code,const std::string& entry) {
#ifdef CARRIER_WEBGPU
    std::lock_guard lock(service_mutex);auto& ctx=context();
    auto result=std::make_shared<ResidentProgramImpl>();
    WGPUBindGroupLayoutEntry entries[4]{};
    for(unsigned i=0;i<4;++i){entries[i].binding=i;entries[i].visibility=wgpu::ShaderStage::Compute;
        entries[i].buffer.type=i==3?wgpu::BufferBindingType::Uniform:wgpu::BufferBindingType::Storage;}
    entries[3].buffer.minBindingSize=256;
    wgpu::BindGroupLayoutDescriptor ld=wgpu::Default;ld.entryCount=4;ld.entries=entries;
    result->layout=ctx.device->createBindGroupLayout(ld);
    WGPUBindGroupLayout raw_layout=*result->layout;
    wgpu::PipelineLayoutDescriptor pd=wgpu::Default;pd.bindGroupLayoutCount=1;pd.bindGroupLayouts=&raw_layout;
    wgpu::raii::PipelineLayout layout=ctx.device->createPipelineLayout(pd);
    wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(code);
    wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
    wgpu::raii::ShaderModule shader=ctx.device->createShaderModule(sd);ctx.check();
    wgpu::ComputePipelineDescriptor cd=wgpu::Default;cd.layout=*layout;cd.compute.module=*shader;cd.compute.entryPoint=wgpu::StringView(entry);
    result->pipeline=ctx.device->createComputePipeline(cd);ctx.check();return result;
#else
    (void)code;(void)entry;throw GpuUnavailable("WebGPU disabled at build time");
#endif
}
void ResidentCompute::submit(std::span<const ResidentDispatch> commands) {
#ifdef CARRIER_WEBGPU
    if(commands.empty())return;
    std::lock_guard lock(service_mutex);auto& ctx=context();
    if(commands.size()>ctx.buffer_limit/256)throw std::length_error("resident metadata buffer too large");
    std::vector<std::array<std::uint32_t,64>> parameters;parameters.reserve(commands.size());
    for(const auto& command:commands){
        if(!dynamic_cast<ResidentProgramImpl*>(command.program.get()))throw std::invalid_argument("invalid resident program");
        for(auto groups:command.groups)if(!groups || groups>ctx.phase_dispatch_limit)throw std::length_error("resident workgroup count exceeds device limit");
        for(const auto& b:command.buffers)(void)resident_buffer(b);
        parameters.push_back(command.parameters);
    }
    auto metadata=ctx.buffer(parameters.size()*256,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);
    ctx.queue->writeBuffer(*metadata,0,parameters.data(),parameters.size()*256);
    wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=ctx.device->createCommandEncoder(ed);
    for(std::size_t i=0;i<commands.size();++i){
        const auto& command=commands[i];auto& program=*static_cast<ResidentProgramImpl*>(command.program.get());
        wgpu::BindGroupEntry e[4];for(auto& item:e)item=wgpu::Default;
        for(unsigned j=0;j<3;++j){auto& b=resident_buffer(command.buffers[j]);e[j].binding=j;e[j].buffer=*b.buffer;e[j].size=b.bytes;}
        e[3].binding=3;e[3].buffer=*metadata;e[3].offset=i*256;e[3].size=256;
        wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*program.layout;bd.entryCount=4;bd.entries=e;
        wgpu::raii::BindGroup bindings=ctx.device->createBindGroup(bd);
        wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
        pass->setPipeline(*program.pipeline);pass->setBindGroup(0,*bindings,0,nullptr);
        pass->dispatchWorkgroups(command.groups[0],command.groups[1],command.groups[2]);pass->end();
    }
    wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);auto raw=*command;
    ctx.queue->submit(1,&raw);ctx.check();stats.dispatches+=commands.size();stats.upload_bytes+=parameters.size()*256;
#else
    (void)commands;throw GpuUnavailable("WebGPU disabled at build time");
#endif
}
std::vector<std::byte> ResidentCompute::download(const std::shared_ptr<ResidentBuffer>& buffer,std::size_t offset,std::size_t bytes) {
#ifdef CARRIER_WEBGPU
    std::unique_lock lock(service_mutex);auto& ctx=context();auto& b=resident_buffer(buffer);
    if(offset%4 || bytes%4 || offset>b.bytes || bytes>b.bytes-offset)throw std::out_of_range("resident download bounds");
    if(!bytes)return {};
    auto staging=ctx.buffer(bytes,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
    wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=ctx.device->createCommandEncoder(ed);
    encoder->copyBufferToBuffer(*b.buffer,offset,*staging,0,bytes);
    wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);auto raw=*command;ctx.queue->submit(1,&raw);
    struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;};
    auto mapping=std::make_shared<Mapping>();wgpu::BufferMapCallbackInfo cb=wgpu::Default;
    cb.mode=wgpu::CallbackMode::AllowSpontaneous;cb.userdata1=new std::shared_ptr<Mapping>(mapping);
    cb.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*){
        std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
        (**owner).status=status;(**owner).done.store(true,std::memory_order_release);
    };
    staging->mapAsync(wgpu::MapMode::Read,0,bytes,cb);ctx.wait_ready(lock,[&]{return mapping->done.load(std::memory_order_acquire);});
    if(mapping->status!=WGPUMapAsyncStatus_Success)throw std::runtime_error("resident readback failed");
    const auto* data=static_cast<const std::byte*>(staging->getConstMappedRange(0,bytes));
    std::vector<std::byte> result(data,data+bytes);staging->unmap();stats.download_bytes+=bytes;return result;
#else
    (void)buffer;(void)offset;(void)bytes;throw GpuUnavailable("WebGPU disabled at build time");
#endif
}
