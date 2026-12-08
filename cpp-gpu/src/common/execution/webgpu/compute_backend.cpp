#include "carrier/common/execution/resident_compute.hpp"
#include "carrier/common/execution/progress.hpp"
#include "sampling/distribution/back/gpu-sampling-table/strategy.hpp"
#include "contraction/distribution/back/conditional-gpu/coalescer.hpp"
#include "sampling/individual/back/gpu-histogram/strategy.hpp"
#include "contraction/deferred/back/device-buffer-budget/strategy.hpp"
#include "contraction/deferred/back/gpu-topology-preparation/command.hpp"
#include "contraction/deferred/back/gpu-constants/proxy.hpp"
#include "contraction/deferred/back/multi-phase/command.hpp"
#include "contraction/deferred/back/phase-axis-tile/strategy.hpp"
#include "contraction/deferred/back/phase-table/strategy.hpp"
#include "contraction/deferred/back/phase-tile-fuse/strategy.hpp"
#include "contraction/deferred/back/phase-quadratic/strategy.hpp"
#include "contraction/deferred/back/phase-quadratic/kernel.hpp"
#include "contraction/deferred/back/phase-resident/proxy.hpp"
#include "contraction/individual/back/phase-gather/strategy.hpp"
#include "contraction/deferred/back/phase-inplace/strategy.hpp"
#include "contraction/deferred/back/phase-pair-cache/proxy.hpp"
#include "contraction/individual/back/phase-gather-scratch/proxy.hpp"
#include "contraction/deferred/back/phase-workspace/proxy.hpp"
#include "contraction/individual/back/phase-readback-buffer/proxy.hpp"
#include "contraction/individual/back/phase-fence/command.hpp"
#include "contraction/deferred/back/phase-grid/strategy.hpp"
#include "contraction/deferred/back/phase-specialize/strategy.hpp"
#include "contraction/deferred/back/phase-promote/strategy.hpp"
#include "contraction/deferred/back/phase-defer/strategy.hpp"
#include "contraction/deferred/back/rx-arithmetic/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/sampling/individual/back/indexed-shot-rng/strategy.hpp"
#include <algorithm>
#include <chrono>
#include <thread>
#include <condition_variable>
#include "carrier/common/execution/workspace_budget.hpp"
#include <atomic>
#include <bit>
#include <mutex>
#include <memory>
#include <limits>
#include <numeric>
#include <list>
#include <map>
#include <cstdlib>
#include <stdexcept>
#ifdef CARRIER_WEBGPU
#define WEBGPU_CPP_IMPLEMENTATION
#include <webgpu/webgpu.hpp>
#include <webgpu/webgpu-raii.hpp>
#include "common/execution/webgpu/buffer_bindings.hpp"
#include "dense_shader.hpp"
#include "contraction/distribution/back/webgpu/prefix_executor.hpp"
#include "sampling/distribution/back/gpu-sampling-table/device.hpp"
#include "sampling/distribution/back/graph-frontier-gpu/device.hpp"
#include "contraction/deferred/back/phase-promote/kernel.hpp"
#include "contraction/deferred/back/phase-specialize/proxy.hpp"
#include "contraction/individual/back/phase-gather-special/proxy.hpp"
#include "contraction/individual/back/phase-gather/kernel.hpp"
#include "contraction/deferred/back/phase-transfer/kernel.hpp"
#include "contraction/deferred/back/multi-phase/kernel.hpp"
#include "contraction/deferred/back/webgpu/conditioned_executor.hpp"
#endif
namespace carrier {
namespace {
std::mutex service_mutex;
// Acquire the subsystem lease before service_mutex; waits release only service_mutex.
std::mutex phase_mutex, sampling_mutex, sliced_mutex;
std::atomic<ComputeBackend> mode{ComputeBackend::automatic};
ComputeStatistics stats;
#ifdef CARRIER_WEBGPU
bool enabled(const char* name) {const char* value=std::getenv(name);return !value || std::string_view(value)!="0";}
struct Context {
    static_assert(sizeof(Complex)==8);
    std::uint64_t storage_limit=0,buffer_limit=0;
    std::mutex error_mutex;
    std::string error;
    wgpu::raii::Instance instance;
    wgpu::raii::Adapter adapter;
    wgpu::raii::Device device;
    wgpu::raii::Queue queue;
    wgpu::raii::ComputePipeline pipeline;
    wgpu::raii::BindGroupLayout layout;
    wgpu::raii::Buffer values, metadata, output, staging;
    wgpu::raii::BindGroup dense_bindings;
    std::array<std::size_t,3> dense_binding_sizes{};
    std::vector<std::uint32_t> dense_previous_meta;
    std::uint32_t phase_dispatch_limit=0;
    wgpu::raii::ComputePipeline phase_pipeline;
    optimization::GatherPipelineCache phase_gather_pipelines;
    wgpu::raii::BindGroupLayout phase_layout;
    wgpu::raii::PipelineLayout phase_pipeline_layout;
    optimization::PhasePipelineCache phase_specializations;
    optimization::PhaseGatherScratch<wgpu::raii::Buffer> phase_gather_scratch;
    struct PhaseSnapshot {
        optimization::Policy optimizations;
        std::vector<wgpu::raii::Buffer> state;
        std::size_t chunk_cells=0,bytes=0;
        unsigned deferred_axes=0,tile_bits=7;
        bool quadratic_enabled=false,tables_enabled=false;
        std::vector<std::array<Complex,2>> input;
        std::vector<PhaseComputeLayer> layers;
    };
    // LRU capacity bounds retention, never the size of a circuit we can execute.
    optimization::PhaseResidentCache<PhaseSnapshot> phase_cache;
    PhaseSnapshot phase_stream_state;
    optimization::PhaseWorkspace<wgpu::raii::Buffer> phase_workspace;
    optimization::PhasePairCache<Complex> phase_pair_cache;
    optimization::PhaseReadbackBuffer<wgpu::raii::Buffer> phase_readback_buffer, phase_readback_second;
    wgpu::raii::ComputePipeline graph_pipeline;
    wgpu::raii::BindGroupLayout graph_layout;
    wgpu::raii::PipelineLayout graph_pipeline_layout;
    wgpu::raii::Buffer graph_arena, graph_metadata, graph_uniforms, graph_staging;
    std::size_t graph_capacity=0, graph_meta_capacity=0, graph_uniform_capacity=0, graph_read_capacity=0;
    std::vector<std::uint32_t> previous_meta, previous_uniforms;
    std::vector<Complex> previous_constants;
    wgpu::raii::ComputePipeline conditional_pipeline;
    wgpu::raii::BindGroupLayout conditional_layout;
    webgpu_detail::PrefixExecutor observable_prefix_executor;
    struct ConditionalReadback {
        wgpu::raii::Buffer values,meta,result,readback;
        webgpu_detail::BufferBindings bindings;
        std::array<std::uint32_t,3> previous_shape{};
        std::size_t input_capacity=0,output_capacity=0,rows=0;
        std::shared_ptr<optimization::FrontierReadback::Mapping> mapping;
    };
    std::vector<std::shared_ptr<ConditionalReadback>> conditional_pool;
    wgpu::raii::ComputePipeline frontier_pipeline;
    std::list<std::shared_ptr<optimization::FrontierDevicePlan>> frontier_plans;
    std::vector<std::shared_ptr<optimization::FrontierReadback>> frontier_pool;
    wgpu::raii::ComputePipeline sampling_pipeline, sampling_histogram_pipeline, sampling_compact_pipeline;
    wgpu::raii::Buffer sampling_owners, sampling_counts, sampling_packed, sampling_cursors;
    std::size_t sampling_cursors_capacity=0;
    std::size_t sampling_owners_capacity=0,sampling_counts_capacity=0,sampling_packed_capacity=0;
    wgpu::raii::BindGroupLayout sampling_layout,sampling_histogram_layout,sampling_compact_layout;
    webgpu_detail::BufferBindings sampling_bindings,sampling_histogram_bindings,sampling_compact_bindings;
    wgpu::raii::Buffer sampling_probabilities, sampling_topology, sampling_random, sampling_keys, sampling_staging;
    std::size_t sampling_p_capacity=0,sampling_t_capacity=0,sampling_r_capacity=0,sampling_k_capacity=0;
    std::vector<Real> sampling_previous_p;
    std::vector<std::uint32_t> sampling_previous_t;
    std::size_t values_capacity=0, metadata_capacity=0, output_capacity=0;
    std::unique_ptr<webgpu_detail::ConditionedExecutor> sliced_executor;
    void check() {
        std::lock_guard lock(error_mutex);
        if(!error.empty()) throw std::runtime_error("WebGPU: "+error);
    }
    template<class Ready> void wait_ready(std::unique_lock<std::mutex>& lock,Ready ready) {
        while(!ready()) {
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            lock.lock();device->poll(false,nullptr);check();
        }
    }
    void wait_submitted(std::unique_lock<std::mutex>& lock) {
        struct Completion {std::atomic<bool> done=false;WGPUQueueWorkDoneStatus status=WGPUQueueWorkDoneStatus_Error;};
        auto completion=std::make_shared<Completion>();wgpu::QueueWorkDoneCallbackInfo callback=wgpu::Default;
        callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Completion>(completion);
        callback.callback=[](WGPUQueueWorkDoneStatus status,void* data,void*) {
            std::unique_ptr<std::shared_ptr<Completion>> owner(static_cast<std::shared_ptr<Completion>*>(data));
            (**owner).status=status;(**owner).done.store(true,std::memory_order_release);
        };
        queue->onSubmittedWorkDone(callback);
        wait_ready(lock,[&]{return completion->done.load(std::memory_order_acquire);});
        if(completion->status!=WGPUQueueWorkDoneStatus_Success)throw std::runtime_error("GPU submission completion failed");
    }
    Context() {
        wgpu::InstanceDescriptor desc=wgpu::Default;
        instance=wgpu::createInstance(desc);
        if(!instance) throw GpuUnavailable("WebGPU instance creation failed");
        wgpu::RequestAdapterOptions options=wgpu::Default;
        options.powerPreference=wgpu::PowerPreference::HighPerformance;
#ifdef __APPLE__
        options.backendType=wgpu::BackendType::Metal;
#else
        options.backendType=wgpu::BackendType::Vulkan;
#endif
        adapter=instance->requestAdapter(options);
        if(!adapter) throw GpuUnavailable("No native WebGPU adapter available");
        wgpu::AdapterInfo info=wgpu::Default;
        if(adapter->getInfo(&info)!=wgpu::Status::Success) throw std::runtime_error("WebGPU adapter info failed");
        stats.adapter=std::string(std::string_view(wgpu::StringView(info.device)));
        const auto type=info.adapterType;
        wgpuAdapterInfoFreeMembers(info);
        if(type==wgpu::AdapterType::CPU) throw GpuUnavailable("WebGPU adapter is software; hardware GPU required");
        wgpu::DeviceDescriptor device_desc=wgpu::Default;
        device_desc.uncapturedErrorCallbackInfo.userdata1=this;
        device_desc.uncapturedErrorCallbackInfo.callback=[](WGPUDevice const*,WGPUErrorType,WGPUStringView message,void* data,void*) {
            auto& self=*static_cast<Context*>(data);
            std::lock_guard lock(self.error_mutex);
            self.error=std::string(std::string_view(wgpu::StringView(message)));
        };
        device_desc.deviceLostCallbackInfo.mode=wgpu::CallbackMode::AllowSpontaneous;
        device_desc.deviceLostCallbackInfo.userdata1=this;
        device_desc.deviceLostCallbackInfo.callback=[](WGPUDevice const*,WGPUDeviceLostReason reason,WGPUStringView message,void* data,void*) {
            if(reason==WGPUDeviceLostReason_Destroyed) return;
            auto& self=*static_cast<Context*>(data);
            std::lock_guard lock(self.error_mutex);
            self.error="device lost: "+std::string(std::string_view(wgpu::StringView(message)));
        };
        wgpu::Limits supported=wgpu::Default,required=wgpu::Default;
        if(adapter->getLimits(&supported)!=wgpu::Status::Success) throw GpuUnavailable("WebGPU adapter limits unavailable");
        required.maxStorageBufferBindingSize=supported.maxStorageBufferBindingSize;
        required.maxBufferSize=supported.maxBufferSize;
        // Vulkan can report UINT64_MAX, which the C API interprets as an
        // unspecified request and replaces with the 256 MiB default. Request
        // the largest explicit value instead of passing that sentinel through.
        if(required.maxBufferSize==WGPU_LIMIT_U64_UNDEFINED) --required.maxBufferSize;
        required.maxComputeWorkgroupsPerDimension=supported.maxComputeWorkgroupsPerDimension;
        device_desc.requiredLimits=&required;
        device=adapter->requestDevice(device_desc);
        if(!device) throw std::runtime_error("WebGPU device creation failed");
        wgpu::Limits enabled=wgpu::Default;
        if(device->getLimits(&enabled)!=wgpu::Status::Success) throw GpuUnavailable("WebGPU device limits unavailable");
        storage_limit=std::min<std::uint64_t>(enabled.maxStorageBufferBindingSize,enabled.maxBufferSize);
        buffer_limit=enabled.maxBufferSize;
        phase_dispatch_limit=enabled.maxComputeWorkgroupsPerDimension;
        queue=device->getQueue();
    }
    void prepare_dense() {
        if(pipeline)return;
        wgpu::ShaderSourceWGSL source=wgpu::Default;
        source.code=wgpu::StringView(dense_shader);
        wgpu::ShaderModuleDescriptor shader_desc=wgpu::Default;
        shader_desc.nextInChain=&source.chain;
        wgpu::raii::ShaderModule shader=device->createShaderModule(shader_desc);
        check();
        wgpu::ComputePipelineDescriptor pipeline_desc=wgpu::Default;
        pipeline_desc.compute.module=*shader;
        pipeline_desc.compute.entryPoint=wgpu::StringView("main");
        pipeline=device->createComputePipeline(pipeline_desc);
        check();
        layout=pipeline->getBindGroupLayout(0);
    }
    wgpu::raii::Buffer buffer(std::size_t bytes,wgpu::BufferUsage usage) {
        if(bytes>buffer_limit || ((usage&wgpu::BufferUsage::Storage)!=wgpu::BufferUsage::None && bytes>storage_limit))
            throw GpuUnavailable("GPU buffer exceeds device capacity");
        wgpu::BufferDescriptor desc=wgpu::Default;
        desc.size=bytes;desc.usage=usage;
        auto result=device->createBuffer(desc);check();return result;
    }
    std::vector<std::uint32_t> run_sampling(std::uint32_t qubits,std::span<const std::uint32_t> topology,
        std::span<const Real> probabilities,std::span<const Real> random,std::uint32_t shots,bool indexed_draws,std::optional<std::uint64_t> seed,bool histogram,optimization::Policy policy,std::span<const std::uint32_t> shot_seeds,std::unique_lock<std::mutex>& lock) {
        return optimization::ResidentGpuSamplingTable::execute(*this,stats,sampling_shader,qubits,topology,probabilities,random,shots,indexed_draws,seed,histogram,policy,shot_seeds,[&](auto ready){wait_ready(lock,ready);});
    }


    std::shared_ptr<ConditionalReadback> submit_conditionals(std::span<const Real> input,std::uint32_t width,bool lazy) {
        check();
        if(!conditional_pipeline) {
            wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(conditional_shader);
            wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
            wgpu::raii::ShaderModule shader=device->createShaderModule(sd);check();
            wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;pd.compute.entryPoint=wgpu::StringView("main");
            conditional_pipeline=device->createComputePipeline(pd);check();conditional_layout=conditional_pipeline->getBindGroupLayout(0);
        }
        const auto rows=input.size()/width,kb=rows*16;
        const std::array<std::uint32_t,3> shape{std::uint32_t(rows),width,std::uint32_t(lazy)};
        auto pending=conditional_pool.empty()?std::make_shared<ConditionalReadback>():conditional_pool.back();
        if(!conditional_pool.empty())conditional_pool.pop_back();
        pending->rows=rows;
        pending->mapping=std::make_shared<optimization::FrontierReadback::Mapping>();
        if(input.size_bytes()>pending->input_capacity) {
            pending->bindings.reset();
            pending->values=buffer(input.size_bytes(),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
            pending->input_capacity=input.size_bytes();
        }
        if(!pending->meta)pending->meta=buffer(12,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
        if(kb>pending->output_capacity) {
            pending->bindings.reset();
            pending->result=buffer(kb,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);
            pending->readback=buffer(kb,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
            pending->output_capacity=kb;
        }
        auto& values=pending->values;auto& meta=pending->meta;
        auto& result_buffer=pending->result;auto& readback=pending->readback;
        queue->writeBuffer(*values,0,input.data(),input.size_bytes());
        stats.upload_bytes+=input.size_bytes();
        if(pending->previous_shape!=shape) {
            queue->writeBuffer(*meta,0,shape.data(),12);stats.upload_bytes+=12;pending->previous_shape=shape;
        }
        wgpu::BindGroupEntry entries[3];for(auto& e:entries)e=wgpu::Default;
        entries[0].binding=0;entries[0].buffer=*values;entries[0].size=input.size_bytes();
        entries[1].binding=1;entries[1].buffer=*meta;entries[1].size=12;
        entries[2].binding=2;entries[2].buffer=*result_buffer;entries[2].size=kb;
        auto& bindings=pending->bindings.get(*device,*conditional_layout,entries);
        wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(ed);
        wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pd);
        pass->setPipeline(*conditional_pipeline);pass->setBindGroup(0,*bindings,0,nullptr);const auto groups=std::uint32_t((rows+63)/64);pass->dispatchWorkgroups(std::min(65535u,groups),1,(groups+65534)/65535);pass->end();
        encoder->copyBufferToBuffer(*result_buffer,0,*readback,0,kb);
        wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);
        auto raw=*command;queue->submit(1,&raw);check();
        using Mapping=optimization::FrontierReadback::Mapping;
        wgpu::BufferMapCallbackInfo callback=wgpu::Default;
        callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Mapping>(pending->mapping);
        callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
            std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
            (**owner).status=status;(**owner).done.store(true,std::memory_order_release);(**owner).ready.notify_all();
        };
        readback->mapAsync(wgpu::MapMode::Read,0,kb,callback);
        ++stats.dispatches;stats.jobs+=rows;stats.conditional_pairs+=rows;++stats.conditional_batches;
        return pending;
    }

    std::size_t phase_grid_x(std::size_t groups,const optimization::Policy& policy) const {
        return optimization::phase_grid(policy).execute({groups,phase_dispatch_limit});
    }

    std::vector<Complex> gather_phase(const PhaseSnapshot& snapshot,std::span<const std::uint32_t> keys,std::unique_lock<std::mutex>& lock) {
        return optimization::gather_phase(*this,snapshot,keys,stats,enabled,phase_gather_shader,[&](auto ready){wait_ready(lock,ready);});
    }

    void finish_phase(PhaseSnapshot& snapshot,unsigned remaining_axes=0) {
        optimization::complete_phase_snapshot(*this,snapshot,remaining_axes,stats);
    }

    wgpu::raii::ComputePipeline& specialized_phase(std::span<const std::uint32_t> uniforms) {
        return phase_specializations.get(*this,uniforms,phase_batch_shader,stats);
    }

    std::vector<Complex> run_phase_layers(std::span<const std::array<Complex,2>> input,
        std::span<const PhaseComputeLayer> layers,
        std::optional<std::span<const std::uint32_t>> keys,bool streaming,optimization::Policy policy,std::unique_lock<std::mutex>& lock) {
        check();
        if(!phase_pipeline) {
            wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(phase_batch_shader);
            wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
            wgpu::raii::ShaderModule shader=device->createShaderModule(sd);check();
            std::array<WGPUBindGroupLayoutEntry,6> bindings{};
            for(unsigned i=0;i<bindings.size();++i) {
                bindings[i].binding=i;bindings[i].visibility=wgpu::ShaderStage::Compute;
                bindings[i].buffer.hasDynamicOffset=i==2;
                bindings[i].buffer.type=i==2?wgpu::BufferBindingType::Uniform:(i==1?wgpu::BufferBindingType::ReadOnlyStorage:wgpu::BufferBindingType::Storage);
            }
            wgpu::BindGroupLayoutDescriptor ld=wgpu::Default;ld.entryCount=bindings.size();ld.entries=bindings.data();
            phase_layout=device->createBindGroupLayout(ld);
            WGPUBindGroupLayout raw_layout=*phase_layout;
            wgpu::PipelineLayoutDescriptor layout_descriptor=wgpu::Default;
            layout_descriptor.bindGroupLayoutCount=1;layout_descriptor.bindGroupLayouts=&raw_layout;
            phase_pipeline_layout=device->createPipelineLayout(layout_descriptor);
            wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;pd.compute.entryPoint=wgpu::StringView("main");
            pd.layout=*phase_pipeline_layout;
            phase_pipeline=device->createComputePipeline(pd);check();
        }
        const auto width=input.size(),size=std::size_t(1)<<width;
        const auto chunk_cells=optimization::DeviceBufferBudget(policy).phase_chunk(size,storage_limit,std::getenv("CARRIER_PHASE_CHUNK_MIB"));
        const auto chunks=size/chunk_cells;
        const std::size_t chunk_bits=std::bit_width(chunk_cells)-1;
        const auto bytes=chunk_cells*sizeof(Complex);
        unsigned requested_tile_bits=width>=20?9:7;
        if(const char* value=std::getenv("CARRIER_PHASE_TILE_CELLS")) {
            const std::string_view text(value);
            if(text=="128") requested_tile_bits=7;
            else if(text=="256") requested_tile_bits=8;
            else if(text=="512") requested_tile_bits=9;
            else throw std::invalid_argument("CARRIER_PHASE_TILE_CELLS must be 128, 256 or 512");
        }
        const unsigned tile_bits=std::min<unsigned>(requested_tile_bits,chunk_bits);
        const auto tile_cells=std::size_t(1)<<tile_bits;
        const char* table_setting=std::getenv("CARRIER_PHASE_TABLES");
        const bool tables_enabled=optimization::phase_tables(policy,!table_setting || std::string_view(table_setting)!="0").execute({width,tile_bits});
        const auto split=tile_bits+(width-tile_bits)/2;
        const auto left_offset=width*6+2+width+width*width+tile_cells;
        const auto right_offset=left_offset+(tables_enabled?(std::size_t(1)<<(split-tile_bits))*(tile_bits+1):0);
        const auto local_cells=right_offset+(tables_enabled?(std::size_t(1)<<(width-split))*(split+1):0);
        const auto local_bytes=local_cells*sizeof(Complex);
        const auto upload_cells=std::min<std::size_t>(size,8*1024*1024/sizeof(Complex));
        wgpu::CommandEncoderDescriptor ed=wgpu::Default;
        const char* setting=std::getenv("CARRIER_PHASE_QUADRATIC");
        const bool quadratic_enabled=policy.enabled("0109",!setting || std::string_view(setting)!="0");
        const bool cooperative=streaming && chunks<=4 && policy.enabled("0130",enabled("CARRIER_PHASE_COOPERATIVE_GATHER")) &&
            enabled("CARRIER_PHASE_GATHER") && enabled("CARRIER_PHASE_GATHER_FUSED") && optimization::identical_rx(layers.back().output);
        auto deferred_axes=optimization::phase_defer(policy).execute({width,size,chunk_bits,tile_bits,keys.has_value(),keys?keys->size():0,streaming,cooperative});
        auto matches=[&](const PhaseSnapshot& entry) {
            return optimization::phase_promotion(policy).execute({entry.deferred_axes,deferred_axes}) && entry.optimizations==policy && entry.chunk_cells==chunk_cells && entry.tile_bits==tile_bits && entry.tables_enabled==tables_enabled &&
                entry.quadratic_enabled==quadratic_enabled &&
                std::equal(input.begin(),input.end(),entry.input.begin(),entry.input.end()) &&
                std::equal(layers.begin(),layers.end(),entry.layers.begin(),entry.layers.end());
        };
        PhaseSnapshot transient;
        auto entry=phase_cache.acquire(streaming?phase_stream_state:transient,
            optimization::phase_resident(policy).execute(streaming),size*sizeof(Complex),optimization::phase_resident_budget(storage_limit),matches,
            [&](const PhaseSnapshot& prior){return prior.optimizations==policy &&
                std::equal(input.begin(),input.end(),prior.input.begin(),prior.input.end()) &&
                std::equal(layers.begin(),layers.end(),prior.layers.begin(),prior.layers.end());});
        auto& snapshot=entry.snapshot;const bool cached=entry.cached;
        auto& arena=snapshot.state;
        if(cached) {
            if(snapshot.deferred_axes>deferred_axes) finish_phase(snapshot,deferred_axes);
            deferred_axes=snapshot.deferred_axes;
        }
        if(!cached) {
            optimization::PhaseSubmissionWindow submission_window(policy.enabled("0117"));
            auto wait_submission=[&]{wait_submitted(lock);++stats.phase_submission_waits;};
            if(streaming && (snapshot.chunk_cells!=chunk_cells || snapshot.state.size()!=chunks)) snapshot.state.clear();
            snapshot.chunk_cells=chunk_cells;snapshot.quadratic_enabled=quadratic_enabled;
            snapshot.tile_bits=tile_bits;snapshot.tables_enabled=tables_enabled;
            snapshot.deferred_axes=deferred_axes;snapshot.bytes=size*sizeof(Complex);
            std::vector<wgpu::raii::Buffer> spectrum;
            const auto is_quadratic=[&](const PhaseComputeLayer& layer) {
                return optimization::phase_quadratic(policy,quadratic_enabled).execute(layer);
            };
            const auto storage=optimization::phase_storage(policy).execute(layers.size());
            const bool needs_spectrum=storage.needs_spectrum(std::all_of(layers.begin(),layers.end(),is_quadratic));
            for(std::size_t c=0;c<chunks;++c) {
                if(c>=arena.size()) {
                    arena.push_back(buffer(bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc|wgpu::BufferUsage::CopyDst));
                    if(streaming) ++stats.phase_stream_allocations;
                }
                if(needs_spectrum) {spectrum.push_back(buffer(bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst));++stats.phase_spectrum_allocations;}
            }
            auto workspace=[&](std::size_t index,std::size_t requested,wgpu::BufferUsage usage) -> wgpu::raii::Buffer& {
                return phase_workspace.acquire(index,requested,policy,[&](std::size_t bytes){
                    auto result=buffer(bytes,usage);++stats.phase_workspace_allocations;return result;
                });
            };
            auto& dummy_state=workspace(0,8,wgpu::BufferUsage::Storage);
            auto& dummy_spectrum=workspace(1,8,wgpu::BufferUsage::Storage);
            auto& dummy_state_peer=workspace(2,8,wgpu::BufferUsage::Storage);
            auto& dummy_spectrum_peer=workspace(3,8,wgpu::BufferUsage::Storage);
            auto& matrices=workspace(4,local_bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
            auto& params=workspace(5,(2*width+1)*chunks*256,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);
            std::vector<Complex> local,coefficients;
            for(std::size_t layer=0;layer<layers.size();++layer) {
                if(optimization::layer_storage(policy).execute(layer))optimization::renew_phase_layer(*this,arena,spectrum,bytes,needs_spectrum,stats);
                const bool quadratic=is_quadratic(layers[layer]);
                // The separate spectrum contains the preceding Walsh transform;
                // phase application and mixing only mutate the state buffers.
                const bool reuse_spectrum=layer>0 && !quadratic && !storage.inplace &&
                    policy.enabled("0151") && !is_quadratic(layers[layer-1]) &&
                    layers[layer].spectrum==layers[layer-1].spectrum;
                const auto fused_axes=optimization::phase_tile_fusion(policy).execute({quadratic,tile_bits,unsigned(layer+1==layers.size()?width-deferred_axes:width)});
                auto& phase_buffers=storage.phase_buffers(arena,spectrum);
                using Step=optimization::PhaseAxisStep;
                std::vector<Step> schedule;
                auto transform=[&](bool mixing) {
                    const auto end=mixing && layer+1==layers.size()?width-deferred_axes:width;
                    auto steps=optimization::phase_axis_tiles(policy).execute({end,chunk_bits,chunks,tile_bits,mixing?fused_axes:0,mixing});
                    schedule.insert(schedule.end(),steps.begin(),steps.end());
                };
                if(!quadratic && !reuse_spectrum) transform(false);
                for(std::size_t c=0;c<chunks;++c) schedule.push_back({std::uint32_t(c),std::uint32_t(c),0,
                    storage.mode(quadratic,layer),fused_axes});
                transform(true);
                const auto steps=schedule.size(),uniform_bytes=steps*256;
                if(!quadratic && !reuse_spectrum) {
                    optimization::upload_phase(*this,layers[layer].spectrum,phase_buffers,bytes,chunk_cells,upload_cells,coefficients,stats,policy);
                }
                local.clear();
                for(std::size_t q=0;q<width;++q) {
                    local.insert(local.end(),input[q].begin(),input[q].end());
                    local.insert(local.end(),layers[layer].output[q].begin(),layers[layer].output[q].end());
                }
                Complex product{1,0};bool uniform_input=true;
                for(const auto& pair:input) {
                    uniform_input=uniform_input && pair[0]==pair[1];
                    const auto a=product,b=pair[0];product={a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};
                }
                local.push_back(product);
                local.resize(local_cells);
                if(quadratic) {
                    optimization::prepare_quadratic_phase(local,layers[layer].spectrum,width,tile_bits,tables_enabled,split,left_offset,right_offset,phase_pair_cache,stats,policy);
                }

                std::uint32_t rx_mask=0;
                for(std::size_t q=0;q<width;++q) {
                    const auto& m=layers[layer].output[q];
                    if(optimization::rx_kernel(policy).accepts(m)) rx_mask|=1u<<q;
                }
                std::vector<std::uint32_t> uniforms(steps*64);
                for(std::size_t i=0;i<steps;++i) {
                    const auto& step=schedule[i];
                    uniforms[i*64]=chunk_cells;uniforms[i*64+1]=width;
                    uniforms[i*64+2]=step.axis;
                    uniforms[i*64+3]=step.mode;
                    uniforms[i*64+4]=step.chunk*chunk_cells;
                    uniforms[i*64+5]=step.axes;uniforms[i*64+6]=uniform_input;uniforms[i*64+7]=rx_mask;
                    uniforms[i*64+8]=tile_bits;uniforms[i*64+9]=quadratic && tables_enabled?split:0;
                    uniforms[i*64+10]=left_offset;uniforms[i*64+11]=right_offset;
                }
                // Queue writes follow the preceding layer submission. State remains
                // resident, while coefficients and local matrices reuse their buffers.
                submission_window.before(local_bytes+uniform_bytes,wait_submission);
                queue->writeBuffer(*matrices,0,local.data(),local_bytes);
                queue->writeBuffer(*params,0,uniforms.data(),uniform_bytes);
                wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(ed);
                const bool separate_passes=std::getenv("CARRIER_GPU_SEPARATE_PASSES") && std::string_view(std::getenv("CARRIER_GPU_SEPARATE_PASSES"))=="1";
                wgpu::ComputePassDescriptor pass_desc=wgpu::Default;wgpu::raii::ComputePassEncoder pass;if(!separate_passes)pass=encoder->beginComputePass(pass_desc);
                std::map<std::array<std::uint32_t,4>,wgpu::raii::BindGroup> binding_cache;
                for(std::size_t i=0;i<steps;++i) {
                    if(separate_passes)pass=encoder->beginComputePass(pass_desc);
                    const auto& step=schedule[i];const bool cross=step.chunk!=step.peer;
                    wgpu::BindGroupEntry entries[6];for(auto& e:entries)e=wgpu::Default;
                    const bool spectrum_step=step.mode==0 || step.mode==4 || step.mode==6 || step.mode==11;
                    const bool state_bound=storage.binds_state(spectrum_step);
                    const bool spectrum_bound=storage.binds_spectrum(quadratic,spectrum_step);
                    entries[0].binding=0;entries[0].buffer=state_bound?*arena[step.chunk]:*dummy_state;entries[0].size=state_bound?bytes:8;
                    entries[1].binding=1;entries[1].buffer=*matrices;entries[1].size=local_bytes;
                    entries[2].binding=2;entries[2].buffer=*params;entries[2].offset=0;entries[2].size=48;
                    entries[3].binding=3;entries[3].buffer=spectrum_bound?*phase_buffers[step.chunk]:*dummy_spectrum;entries[3].size=spectrum_bound?bytes:8;
                    entries[4].binding=4;entries[4].buffer=cross && state_bound?*arena[step.peer]:*dummy_state_peer;entries[4].size=cross && state_bound?bytes:8;
                    entries[5].binding=5;entries[5].buffer=cross && spectrum_bound?*phase_buffers[step.peer]:*dummy_spectrum_peer;entries[5].size=cross && spectrum_bound?bytes:8;
                    wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*phase_layout;bd.entryCount=6;bd.entries=entries;
                    const std::array<std::uint32_t,4> key{step.chunk,step.peer,std::uint32_t(state_bound),std::uint32_t(spectrum_bound)};
                    auto found=binding_cache.find(key);if(found==binding_cache.end())found=binding_cache.emplace(key,device->createBindGroup(bd)).first;
                    auto& bindings=found->second;
                    auto& pipeline=optimization::phase_specialization(policy).execute({streaming,width,chunks,steps,enabled("CARRIER_PHASE_SPECIALIZE"),policy})?
                        specialized_phase(std::span<const std::uint32_t>(uniforms).subspan(i*64,12)):phase_pipeline;
                    const auto dynamic=std::uint32_t(i*256);pass->setPipeline(*pipeline);pass->setBindGroup(0,*bindings,1,&dynamic);
                    const bool pointwise=step.mode==1 || step.mode==3 || step.mode==10;
                    const auto cells=pointwise || cross?chunk_cells:chunk_cells/2;
                    const auto groups=(step.mode==11 || step.mode==12)?chunk_cells/(16u<<step.axes):
                        ((step.mode==8 || step.mode==9 || step.mode==4 || step.mode==5)?(chunk_cells+tile_cells-1)/tile_cells:(cells+63)/64);
                    const auto x=phase_grid_x(groups,policy),y=(groups+x-1)/x;
                    if(y>phase_dispatch_limit) throw GpuUnavailable("GPU phase batch exceeds device dispatch capacity");
                    pass->dispatchWorkgroups(x,y,1);if(separate_passes)pass->end();
                }
                if(!separate_passes)pass->end();
                wgpu::CommandBufferDescriptor cd=wgpu::Default;
                wgpu::raii::CommandBuffer command=encoder->finish(cd);check();auto raw=*command;queue->submit(1,&raw);check();
                // Keep inter-layer staging bounded, but let the final readback
                // fence cover both the final compute submission and its copy.
                submission_window.submitted(local_bytes+uniform_bytes,layer+1==layers.size(),wait_submission);
                stats.dispatches+=steps;stats.upload_bytes+=local_bytes+uniform_bytes;
            }
            snapshot.optimizations=policy; snapshot.input.assign(input.begin(),input.end());snapshot.layers.assign(layers.begin(),layers.end());
            if(streaming) {++stats.phase_stream_blocks;stats.phase_stream_bytes=snapshot.bytes;}
        }
        bool gather=keys && width>=10 && (streaming || keys->size()>=64);
        if(const char* value=std::getenv("CARRIER_PHASE_GATHER")) gather=std::string_view(value)!="0";
        if(optimization::phase_gather(policy,gather).execute(keys && !keys->empty())) {
            auto result=gather_phase(snapshot,*keys,lock);
            for(const auto& v:result) if(!std::isfinite(v.real)||!std::isfinite(v.imag)) throw std::runtime_error("Non-finite GPU phase batch result");
            ++stats.jobs;return result;
        }
        std::vector<std::uint32_t> expanded_keys;
        auto read_keys=keys;
        const auto suffix_size=std::size_t(1)<<deferred_axes;
        if(deferred_axes) {
            expanded_keys.reserve(keys->size()*suffix_size);
            const auto mask=(std::uint32_t(1)<<(width-deferred_axes))-1;
            for(auto key:*keys) for(std::size_t suffix=0;suffix<suffix_size;++suffix)
                expanded_keys.push_back((key&mask)|(suffix<<(width-deferred_axes)));
            read_keys=std::span<const std::uint32_t>(expanded_keys);
        }
        // Reuse a small readback window instead of mapping a second full state
        // alongside the host result (and the caller's worker thread stacks).
        const auto result_size=read_keys?read_keys->size():size;
        if(!result_size) return {};
        // Two bounded windows share one submission and completion fence.
        // The override only reduces the default 8 MiB window, for diagnostics.
        auto read_cells=upload_cells;
        if(const char* value=std::getenv("CARRIER_PHASE_READBACK_KIB")) {
            char* end=nullptr;const auto kib=std::strtoull(value,&end,10);
            if(end!=value && *end=='\0' && kib>0 && kib<=8192)
                read_cells=std::min(read_cells,std::size_t(kib*1024/sizeof(Complex)));
        }
        const auto readback_bytes=std::min(read_cells,result_size)*sizeof(Complex);
        const auto allocate=[&](std::size_t bytes){
            auto result=buffer(bytes,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
            ++stats.phase_readback_allocations;return result;
        };
        std::array<wgpu::raii::Buffer*,2> readbacks{
            &phase_readback_buffer.acquire(readback_bytes,policy,allocate),nullptr};
        if(result_size>read_cells)readbacks[1]=&phase_readback_second.acquire(readback_bytes,policy,allocate);
        std::vector<Complex> result(result_size);
        for(std::size_t first=0;first<result_size;first+=2*read_cells) {
            const auto windows=std::min<std::size_t>(2,(result_size-first+read_cells-1)/read_cells);
            std::array<std::size_t,2> counts{};
            wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(ed);
            for(std::size_t w=0;w<windows;++w) {
                const auto begin=first+w*read_cells;
                const auto count=counts[w]=std::min(read_cells,result_size-begin);
                auto& readback=*readbacks[w];
                if(read_keys) for(std::size_t i=0;i<count;++i)
                    encoder->copyBufferToBuffer(*arena[(*read_keys)[begin+i]/chunk_cells],std::size_t((*read_keys)[begin+i]%chunk_cells)*sizeof(Complex),*readback,i*sizeof(Complex),sizeof(Complex));
                else for(std::size_t copied=0;copied<count;) {
                    const auto offset=begin+copied,part=std::min(count-copied,chunk_cells-offset%chunk_cells);
                    encoder->copyBufferToBuffer(*arena[offset/chunk_cells],(offset%chunk_cells)*sizeof(Complex),*readback,copied*sizeof(Complex),part*sizeof(Complex));
                    copied+=part;
                }
            }
            wgpu::CommandBufferDescriptor cd=wgpu::Default;
            wgpu::raii::CommandBuffer command=encoder->finish(cd);check();auto raw=*command;queue->submit(1,&raw);check();
            struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;};
            std::array<std::shared_ptr<Mapping>,2> mappings;
            for(std::size_t w=0;w<windows;++w) {
                auto mapping=mappings[w]=std::make_shared<Mapping>();wgpu::BufferMapCallbackInfo callback=wgpu::Default;
                callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Mapping>(mapping);
                callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
                    std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
                    (**owner).status=status;(**owner).done.store(true,std::memory_order_release);
                };
                (*readbacks[w])->mapAsync(wgpu::MapMode::Read,0,counts[w]*sizeof(Complex),callback);
            }
            wait_ready(lock,[&]{
                for(std::size_t w=0;w<windows;++w)if(!mappings[w]->done.load(std::memory_order_acquire))return false;
                return true;
            });
            bool failed=false;
            for(std::size_t w=0;w<windows;++w) {
                const auto& mapping=mappings[w];auto& readback=*readbacks[w];
                if(!mapping->done.load(std::memory_order_acquire) || mapping->status!=WGPUMapAsyncStatus_Success) {failed=true;continue;}
                std::copy_n(static_cast<const Complex*>(readback->getConstMappedRange(0,counts[w]*sizeof(Complex))),counts[w],result.begin()+first+w*read_cells);
                readback->unmap();
            }
            if(failed)throw std::runtime_error("WebGPU phase batch readback failed");
            check();
        }
        if(deferred_axes) {
            const auto mul=[](Complex a,Complex b) {return Complex{a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};};
            std::vector<Complex> values(suffix_size);
            for(std::size_t k=0;k<keys->size();++k) {
                std::copy_n(result.begin()+k*suffix_size,suffix_size,values.begin());
                for(unsigned axis=0;axis<deferred_axes;++axis) {
                    const auto q=width-deferred_axes+axis;
                    const auto row=((*keys)[k]>>q)&1;
                    const auto& m=layers.back().output[q];
                    for(std::size_t j=0;j<(suffix_size>>(axis+1));++j) {
                        const auto a=values[2*j],b=values[2*j+1];
                        if(optimization::rx_kernel(policy).accepts(m)) {
                            const auto x=row?b:a,y=row?a:b;const auto c=m[0].real,t=m[1].imag;
                            values[j]={c*x.real-t*y.imag,c*x.imag+t*y.real};
                        } else {const auto x=mul(m[2*row],a),y=mul(m[2*row+1],b);values[j]={x.real+y.real,x.imag+y.imag};}
                    }
                }
                result[k]=values[0];
            }
            result.resize(keys->size());
        }
        for(const auto& v:result) if(!std::isfinite(v.real)||!std::isfinite(v.imag)) throw std::runtime_error("Non-finite GPU phase batch result");
        ++stats.jobs;stats.download_bytes+=result_size*sizeof(Complex);
        return result;
    }

    std::vector<Complex> run_graph(const DenseComputeGraph& graph, const std::vector<std::uint32_t>& meta,std::unique_lock<std::mutex>& service_lock) {
        check();
        if(!graph_pipeline) {
            wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(graph_shader);
            wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
            wgpu::raii::ShaderModule shader=device->createShaderModule(sd);check();
            wgpu::ComputePipelineDescriptor pd=wgpu::Default;pd.compute.module=*shader;
            pd.compute.entryPoint=wgpu::StringView("main");
            WGPUBindGroupLayoutEntry entries[3]{};
            for(unsigned i=0;i<3;++i){entries[i].binding=i;entries[i].visibility=wgpu::ShaderStage::Compute;}
            entries[0].buffer.type=wgpu::BufferBindingType::Storage;
            entries[1].buffer.type=wgpu::BufferBindingType::ReadOnlyStorage;
            entries[2].buffer.type=wgpu::BufferBindingType::Uniform;entries[2].buffer.hasDynamicOffset=true;entries[2].buffer.minBindingSize=16;
            wgpu::BindGroupLayoutDescriptor ld=wgpu::Default;ld.entryCount=3;ld.entries=entries;
            graph_layout=device->createBindGroupLayout(ld);
            WGPUBindGroupLayout raw_layout=*graph_layout;wgpu::PipelineLayoutDescriptor pl=wgpu::Default;pl.bindGroupLayoutCount=1;pl.bindGroupLayouts=&raw_layout;
            graph_pipeline_layout=device->createPipelineLayout(pl);pd.layout=*graph_pipeline_layout;
            graph_pipeline=device->createComputePipeline(pd);check();
        }
        const auto bytes=std::size_t(graph.cells)*sizeof(Complex),mb=meta.size()*sizeof(std::uint32_t);
        std::size_t outputs=0;for(auto [offset,count]:graph.roots) outputs+=count;
        const auto ob=outputs*sizeof(Complex),ub=graph.steps.size()*256;
        if(bytes>storage_limit || mb>storage_limit || ub>buffer_limit || ob>buffer_limit)
            throw GpuUnavailable("GPU graph buffers exceed device capacity");
        if(bytes>graph_capacity) {
            graph_arena=wgpu::raii::Buffer{};graph_capacity=bytes;
            graph_arena=buffer(graph_capacity,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst|wgpu::BufferUsage::CopySrc);
            previous_constants.clear();
        }
        if(mb>graph_meta_capacity) {
            graph_metadata=wgpu::raii::Buffer{};graph_meta_capacity=mb;
            graph_metadata=buffer(graph_meta_capacity,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);previous_meta.clear();
        }
        if(ub>graph_uniform_capacity) {
            graph_uniforms=wgpu::raii::Buffer{};graph_uniform_capacity=ub;
            graph_uniforms=buffer(graph_uniform_capacity,wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst);previous_uniforms.clear();
        }
        if(!graph_staging || ob>graph_read_capacity) {
            graph_staging=wgpu::raii::Buffer{};graph_read_capacity=ob;
            graph_staging=buffer(graph_read_capacity,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
        }
        // The constant prefix is never overwritten by kernels. Upload only its changed span.
        stats.upload_bytes+=optimization::ChangedGraphConstants::upload(previous_constants,graph.constants,graph.optimizations,
            [&](std::size_t offset,const Complex* values,std::size_t bytes){queue->writeBuffer(*graph_arena,offset,values,bytes);});
        if(previous_meta!=meta) {
            queue->writeBuffer(*graph_metadata,0,meta.data(),mb);stats.upload_bytes+=mb;previous_meta=meta;
        }
        std::vector<std::uint32_t> uniforms(graph.steps.size()*64);
        for(std::size_t i=0;i<graph.steps.size();++i) uniforms[i*64]=i*6;
        if(previous_uniforms!=uniforms) {
            queue->writeBuffer(*graph_uniforms,0,uniforms.data(),ub);stats.upload_bytes+=ub;previous_uniforms=uniforms;
        }
        wgpu::CommandEncoderDescriptor ed=wgpu::Default;
        wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(ed);
        wgpu::BindGroupEntry entries[3];for(auto& e:entries)e=wgpu::Default;
        entries[0].binding=0;entries[0].buffer=*graph_arena;entries[0].size=bytes;
        entries[1].binding=1;entries[1].buffer=*graph_metadata;entries[1].size=mb;
        entries[2].binding=2;entries[2].buffer=*graph_uniforms;entries[2].size=16;
        wgpu::BindGroupDescriptor bd=wgpu::Default;bd.layout=*graph_layout;bd.entryCount=3;bd.entries=entries;
        wgpu::raii::BindGroup bindings=device->createBindGroup(bd);
        const bool separate=std::getenv("CARRIER_GPU_SEPARATE_PASSES")!=nullptr;
        wgpu::ComputePassDescriptor pd=wgpu::Default;
        wgpu::raii::ComputePassEncoder pass;
        if(!separate)pass=encoder->beginComputePass(pd);
        for(std::size_t i=0;i<graph.steps.size();++i) {
            if(separate)pass=encoder->beginComputePass(pd);
            const auto offset=std::uint32_t(i*256);
            pass->setPipeline(*graph_pipeline);pass->setBindGroup(0,*bindings,1,&offset);
            const auto groups=(graph.steps[i].dimension/2+63)/64;
            pass->dispatchWorkgroups(std::min(65535u,groups),1,(groups+65534)/65535);
            if(separate)pass->end();
            if(separate && (i+1)%32==0 && i+1<graph.steps.size()) {
                wgpu::CommandBufferDescriptor cd=wgpu::Default;
                wgpu::raii::CommandBuffer command=encoder->finish(cd);check();
                auto raw=*command;queue->submit(1,&raw);check();encoder=device->createCommandEncoder(ed);
            }
        }
        if(!separate)pass->end();
        std::size_t destination=0;
        for(auto [offset,count]:graph.roots) {
            encoder->copyBufferToBuffer(*graph_arena,std::size_t(offset)*sizeof(Complex),*graph_staging,destination,count*sizeof(Complex));
            destination+=count*sizeof(Complex);
        }
        wgpu::CommandBufferDescriptor cd=wgpu::Default;
        wgpu::raii::CommandBuffer command=encoder->finish(cd);check();auto raw=*command;queue->submit(1,&raw);check();
        auto owned_staging=std::move(graph_staging);
        struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;std::mutex mutex;std::condition_variable cv;};
        auto mapping=std::make_shared<Mapping>();wgpu::BufferMapCallbackInfo callback=wgpu::Default;
        callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Mapping>(mapping);
        callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
            std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
            (**owner).status=status;(**owner).done.store(true,std::memory_order_release);(**owner).cv.notify_all();
        };
        owned_staging->mapAsync(wgpu::MapMode::Read,0,ob,callback);service_lock.unlock();
        while(!mapping->done.load(std::memory_order_acquire)) {
            {std::lock_guard poll_lock(service_mutex);device->poll(false,nullptr);check();}
            std::unique_lock wait_lock(mapping->mutex);mapping->cv.wait_for(wait_lock,std::chrono::microseconds(100),[&]{return mapping->done.load(std::memory_order_acquire);});
        }
        service_lock.lock();
        if(!mapping->done.load(std::memory_order_acquire) || mapping->status!=WGPUMapAsyncStatus_Success)
            throw std::runtime_error("WebGPU graph readback failed");
        std::vector<Complex> result(outputs);
        std::copy_n(static_cast<const Complex*>(owned_staging->getConstMappedRange(0,ob)),outputs,result.begin());
        owned_staging->unmap();check();
        if(!graph_staging){graph_staging=std::move(owned_staging);graph_read_capacity=ob;}
        for(auto value:result) if(!std::isfinite(value.real)||!std::isfinite(value.imag))
            throw std::runtime_error("WebGPU graph produced non-finite values");
        stats.dispatches+=graph.steps.size();stats.jobs+=graph.steps.size();stats.download_bytes+=ob;
        return result;
    }
    std::vector<Complex> run(const std::vector<Complex>& data,const std::vector<std::uint32_t>& meta,
                             std::size_t outputs,std::uint32_t max_output,std::unique_lock<std::mutex>& service_lock) {
        prepare_dense();
        check();
        const auto vb=data.size()*sizeof(Complex),mb=meta.size()*sizeof(std::uint32_t),ob=outputs*sizeof(Complex);
        if(vb>values_capacity) {values_capacity=vb;values=buffer(values_capacity,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);dense_bindings={};}
        if(mb>metadata_capacity) {metadata_capacity=mb;metadata=buffer(metadata_capacity,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);dense_bindings={};dense_previous_meta.clear();}
        if(ob>output_capacity) {
            output_capacity=ob;
            output=buffer(output_capacity,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);dense_bindings={};
            staging=buffer(output_capacity,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
        }
        if(!staging)staging=buffer(output_capacity,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);
        queue->writeBuffer(*values,0,data.data(),vb);
        if(dense_previous_meta!=meta) {
            queue->writeBuffer(*metadata,0,meta.data(),mb);stats.upload_bytes+=mb;
            // Bound the host cache for unusually large dense batches.
            if(mb<=8*1024*1024)dense_previous_meta=meta;else dense_previous_meta.clear();
        }
        wgpu::BindGroupEntry entries[3];
        for(auto& entry:entries) entry=wgpu::Default;
        entries[0].binding=0;entries[0].buffer=*values;entries[0].size=vb;
        entries[1].binding=1;entries[1].buffer=*metadata;entries[1].size=mb;
        entries[2].binding=2;entries[2].buffer=*output;entries[2].size=ob;
        wgpu::BindGroupDescriptor bind_desc=wgpu::Default;
        bind_desc.layout=*layout;bind_desc.entryCount=3;bind_desc.entries=entries;
        const std::array<std::size_t,3> binding_sizes{vb,mb,ob};
        if(!dense_bindings || dense_binding_sizes!=binding_sizes) {
            dense_bindings=device->createBindGroup(bind_desc);dense_binding_sizes=binding_sizes;
        }
        wgpu::CommandEncoderDescriptor encoder_desc=wgpu::Default;
        wgpu::raii::CommandEncoder encoder=device->createCommandEncoder(encoder_desc);
        wgpu::ComputePassDescriptor pass_desc=wgpu::Default;
        wgpu::raii::ComputePassEncoder pass=encoder->beginComputePass(pass_desc);
        pass->setPipeline(*pipeline);pass->setBindGroup(0,*dense_bindings,0,nullptr);
        const auto groups=(max_output+63)/64;
        pass->dispatchWorkgroups(std::min(65535u,groups),meta[0],(groups+65534)/65535);pass->end();
        encoder->copyBufferToBuffer(*output,0,*staging,0,ob);
        wgpu::CommandBufferDescriptor command_desc=wgpu::Default;
        wgpu::raii::CommandBuffer command=encoder->finish(command_desc);
        auto raw=*command;queue->submit(1,&raw);check();
        const auto owned_capacity=output_capacity;auto owned_staging=std::move(staging);
        std::vector<Complex> result(outputs);
        struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;std::mutex mutex;std::condition_variable cv;};
        auto mapping=std::make_shared<Mapping>();
        wgpu::BufferMapCallbackInfo callback=wgpu::Default;
        callback.mode=wgpu::CallbackMode::AllowSpontaneous;callback.userdata1=new std::shared_ptr<Mapping>(mapping);
        callback.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
            std::unique_ptr<std::shared_ptr<Mapping>> owner(static_cast<std::shared_ptr<Mapping>*>(data));
            auto& value=**owner;value.status=status;value.done.store(true,std::memory_order_release);value.cv.notify_all();
        };
        owned_staging->mapAsync(wgpu::MapMode::Read,0,ob,callback);
        service_lock.unlock();
        while(!mapping->done.load(std::memory_order_acquire)) {
            {std::lock_guard poll_lock(service_mutex);device->poll(false,nullptr);check();}
            std::unique_lock wait_lock(mapping->mutex);mapping->cv.wait_for(wait_lock,std::chrono::microseconds(100),[&]{return mapping->done.load(std::memory_order_acquire);});
        }
        service_lock.lock();
        if(!mapping->done.load(std::memory_order_acquire) || mapping->status!=WGPUMapAsyncStatus_Success)
            throw std::runtime_error("WebGPU readback mapping failed");
        const auto* mapped=static_cast<const Complex*>(owned_staging->getConstMappedRange(0,ob));
        std::copy_n(mapped,outputs,result.begin());owned_staging->unmap();check();
        if(!staging && owned_capacity>=output_capacity){staging=std::move(owned_staging);}
        for(const auto& value:result) if(!std::isfinite(value.real)||!std::isfinite(value.imag))
            throw std::runtime_error("WebGPU contraction produced non-finite values");
        ++stats.dispatches;stats.jobs+=meta[0];stats.upload_bytes+=vb;stats.download_bytes+=ob;
        return result;
    }
};
Context& context() {
    // The reservation ledger must outlive buffers retained by this context.
    static const auto ledger=WorkspaceBudget::reserved_bytes();(void)ledger;
    static Context value;return value;
}
#endif
}
void ComputeExecutor::select(ComputeBackend value) {mode.store(value,std::memory_order_relaxed);}
ComputeBackend ComputeExecutor::selected() {return optimization::GpuTopologyPreparation{}.read(mode);}
ComputeBackend ComputeExecutor::selected(const optimization::Policy& policy) {return optimization::GpuTopologyPreparation{}.selected(mode,service_mutex,policy);}
std::string ComputeExecutor::initialize() {
    std::lock_guard lock(service_mutex);
#ifdef CARRIER_WEBGPU
    (void)context();return stats.adapter;
#else
    throw std::runtime_error("WebGPU disabled at build time (CARRIER_WEBGPU=OFF)");
#endif
}
std::size_t ComputeExecutor::storage_binding_limit() {
#ifdef CARRIER_WEBGPU
    const auto backend=selected();if(backend==ComputeBackend::cpu)return 0;
    try {std::lock_guard lock(service_mutex);return context().storage_limit;}
    catch(const std::exception&){if(is_gpu_backend(backend))throw;return 0;}
#else
    return 0;
#endif
}
ComputeStatistics ComputeExecutor::statistics() {std::lock_guard lock(service_mutex);return stats;}
std::optional<std::vector<std::vector<Complex>>> ComputeExecutor::dense(std::span<const DenseComputeJob> jobs,optimization::Policy policy) {
    const auto backend=selected();
    if(backend==ComputeBackend::cpu) return {};
    if(jobs.empty()) return std::vector<std::vector<Complex>>{};
    std::size_t work=0;
    for(const auto& job:jobs) {
        if(job.dimension<2 || !std::has_single_bit(job.dimension) ||
           job.eliminated_axis>=static_cast<unsigned>(std::bit_width(job.dimension)-1) || job.offsets.empty() ||
           job.projections.size()!=std::size_t(job.dimension)*job.offsets.size() || job.values.empty())
            throw std::invalid_argument("Invalid GPU dense job shape");
        for(std::size_t i=0;i<job.offsets.size();++i) for(std::size_t k=0;k<job.dimension;++k)
            if(std::uint64_t(job.offsets[i])+job.projections[i*job.dimension+k]>=job.values.size())
                throw std::invalid_argument("GPU dense projection outside input");
        for(const auto& value:job.values) if(!std::isfinite(value.real)||!std::isfinite(value.imag))
            throw std::invalid_argument("Non-finite GPU input");
        work+=job.projections.size();
    }
    // Conservative opt-in threshold; small scalar contractions stay on CPU.
    if(backend==ComputeBackend::automatic && (jobs.size()<8 || work<262144)) return {};
#ifdef CARRIER_WEBGPU
    try {
        std::unique_lock lock(service_mutex);
        auto& gpu=context();
        const optimization::DeviceBufferBudget device_budget(policy);
        std::vector<std::vector<Complex>> split;split.reserve(jobs.size());
        for(std::size_t first=0;first<jobs.size();) {
            std::size_t end=first,values=0,words=1,outputs=0;std::uint32_t maximum=0;
            while(end<jobs.size() && end-first<65535) {
                const auto& job=jobs[end];
                const auto v=values+job.values.size(),m=words+6+job.offsets.size()+job.projections.size(),o=outputs+job.dimension/2;
                if(!device_budget.dense_fits(v,m,o,gpu.storage_limit)) break;
                values=v;words=m;outputs=o;maximum=std::max(maximum,job.dimension/2);++end;
            }
            if(end==first) throw GpuUnavailable("GPU dense job exceeds device storage binding size");
            std::vector<Complex> data;data.reserve(values);
            std::vector<std::uint32_t> meta(1+(end-first)*6);meta.reserve(words);meta[0]=end-first;
            std::size_t out=0;
            for(std::size_t j=first;j<end;++j) {
                const auto& job=jobs[j];const auto base=1+6*(j-first);
                meta[base]=job.dimension;meta[base+1]=job.eliminated_axis;meta[base+2]=job.offsets.size();
                meta[base+3]=out;meta[base+4]=meta.size();
                for(auto offset:job.offsets) meta.push_back(offset+data.size());
                meta[base+5]=meta.size();meta.insert(meta.end(),job.projections.begin(),job.projections.end());
                data.insert(data.end(),job.values.begin(),job.values.end());out+=job.dimension/2;
            }
            auto result=gpu.run(data,meta,outputs,maximum,lock);out=0;
            for(std::size_t j=first;j<end;++j) {const auto count=jobs[j].dimension/2;split.emplace_back(result.begin()+out,result.begin()+out+count);out+=count;}
            first=end;
        }
        return split;
    } catch(const std::exception&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");
    return {};
#endif
}

std::optional<std::vector<Complex>> ComputeExecutor::phase_batch(std::span<const Real> angles,
    std::span<const std::array<Complex,2>> input,std::span<const std::array<Complex,4>> output) {
    if(selected()==ComputeBackend::cpu) return {};
    if(input.empty() || input.size()>=32 || input.size()!=output.size() || angles.size()!=(std::size_t(1)<<input.size()))
        throw std::invalid_argument("Invalid GPU phase batch shape");
    PhaseComputeLayer layer;layer.output.assign(output.begin(),output.end());
    for(std::size_t k=0;k<angles.size();++k) if(angles[k]!=0)
        layer.spectrum.emplace_back(static_cast<std::uint32_t>(k),Complex{angles[k],0});
    return phase_layers(input,std::span<const PhaseComputeLayer>(&layer,1));
}
std::optional<std::vector<Complex>> ComputeExecutor::phase_layers(
    std::span<const std::array<Complex,2>> input,std::span<const PhaseComputeLayer> layers,
        std::optional<std::span<const std::uint32_t>> keys,bool streaming,optimization::Policy policy) {
    const auto backend=selected(policy);if(backend==ComputeBackend::cpu) return {};
    if(input.empty() || input.size()>=32 || layers.empty()) throw std::invalid_argument("Invalid GPU phase layers shape");
    const auto size=std::size_t(1)<<input.size();
    if(keys) for(auto key:*keys) if(key>=size) throw std::out_of_range("GPU phase key outside register");
    auto finite=[](const Complex& a) {return std::isfinite(a.real) && std::isfinite(a.imag);};
    for(const auto& pair:input) for(const auto& a:pair) if(!finite(a)) throw std::invalid_argument("Non-finite GPU phase input");
    for(const auto& layer:layers) {
        if(layer.output.size()!=input.size()) throw std::invalid_argument("Invalid GPU phase matrix shape");
        for(const auto& [mask,a]:layer.spectrum)
            if(mask>=size || !finite(a)) throw std::invalid_argument("Invalid GPU phase coefficient");
        for(const auto& matrix:layer.output) for(const auto& a:matrix)
            if(!finite(a)) throw std::invalid_argument("Non-finite GPU phase matrix");
    }
    if(backend==ComputeBackend::automatic && size<262144) return {};
#ifdef CARRIER_WEBGPU
    try {std::lock_guard lease(phase_mutex);std::unique_lock lock(service_mutex);return context().run_phase_layers(input,layers,keys,streaming,policy,lock);}
    catch(const std::exception&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");
    return {};
#endif
}

std::optional<std::vector<std::vector<Complex>>> ComputeExecutor::graph(const DenseComputeGraph& graph) {
    const auto backend=selected(graph.optimizations);
    if(backend==ComputeBackend::cpu) return {};
    if(graph.steps.empty() || graph.roots.empty() || !graph.cells ||
       graph.constants.empty() || graph.constants.size()>graph.cells)
        throw std::invalid_argument("Invalid GPU graph shape");
    std::vector<std::uint32_t> meta(graph.steps.size()*6);
    std::vector<bool> initialized(graph.cells);std::fill_n(initialized.begin(),graph.constants.size(),true);
    std::size_t work=0;
    for(std::size_t i=0;i<graph.steps.size();++i) {
        const auto& step=graph.steps[i];const auto base=i*6;
        if(step.dimension<2 || !std::has_single_bit(step.dimension) ||
           step.eliminated_axis>=static_cast<unsigned>(std::bit_width(step.dimension)-1) || step.offsets.empty() ||
           step.projections.size()!=step.offsets.size()*step.dimension || step.output<graph.constants.size() ||
           std::uint64_t(step.output)+step.dimension/2>graph.cells)
            throw std::invalid_argument("Invalid GPU graph step");
        if(meta.size()+step.offsets.size()+step.projections.size()>std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("GPU graph metadata exceeds shader address range");
        for(std::size_t input=0;input<step.offsets.size();++input) for(std::size_t k=0;k<step.dimension;++k) {
            const auto address=std::uint64_t(step.offsets[input])+step.projections[input*step.dimension+k];
            if(address>=graph.cells || !initialized[address] || (address>=step.output && address<step.output+step.dimension/2))
                throw std::invalid_argument("GPU graph input is uninitialized or aliases its output");
        }
        std::fill_n(initialized.begin()+step.output,step.dimension/2,true);
        meta[base]=step.dimension;meta[base+1]=step.eliminated_axis;meta[base+2]=step.offsets.size();meta[base+3]=step.output;
        meta[base+4]=meta.size();meta.insert(meta.end(),step.offsets.begin(),step.offsets.end());
        meta[base+5]=meta.size();meta.insert(meta.end(),step.projections.begin(),step.projections.end());work+=step.projections.size();
    }
    std::size_t outputs=0;
    for(auto [offset,count]:graph.roots) {
        if(!count || std::uint64_t(offset)+count>graph.cells) throw std::invalid_argument("Invalid GPU graph root");
        for(std::size_t k=offset;k<std::size_t(offset)+count;++k) if(!initialized[k]) throw std::invalid_argument("Uninitialized GPU graph root");
        outputs+=count;
    }
    for(auto value:graph.constants) if(!std::isfinite(value.real)||!std::isfinite(value.imag)) throw std::invalid_argument("Non-finite GPU graph input");
    if(backend==ComputeBackend::automatic && (graph.steps.size()<8 || work<262144)) return {};
#ifdef CARRIER_WEBGPU
    try {
        std::unique_lock lock(service_mutex);
        auto packed=context().run_graph(graph,meta,lock);std::vector<std::vector<Complex>> result;std::size_t offset=0;
        for(auto [source,count]:graph.roots) {result.emplace_back(packed.begin()+offset,packed.begin()+offset+count);offset+=count;}
        return result;
    } catch(const std::exception&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");
    return {};
#endif
}

std::optional<std::vector<std::uint32_t>> ComputeExecutor::sample_frontier(
    std::shared_ptr<const FrontierComputePlan> plan,std::span<const std::uint32_t> randoms,std::uint32_t shots,bool indexed) {
    if(!plan)throw std::invalid_argument("missing frontier plan");
    const auto backend=selected(plan->optimizations);if(backend==ComputeBackend::cpu)return {};
    if(!shots || randoms.size()!=std::uint64_t(shots)*(indexed?4:plan->metadata[0]))throw std::invalid_argument("invalid frontier random shape");
    const auto key_bytes=std::uint64_t(shots)*((plan->metadata[0]+31)/32+1)*4;
    const auto scratch=std::uint64_t(shots)*plan->metadata[2]*sizeof(Complex);
    if(scratch>std::numeric_limits<std::size_t>::max()/2 || key_bytes>std::numeric_limits<std::size_t>::max()/2)return {};
    const Integer total=Integer(scratch)*2+Integer(key_bytes)*2+randoms.size_bytes()+16;
    if(total>std::numeric_limits<std::size_t>::max())return {};
    const auto bytes=total.convert_to<std::size_t>();
#ifdef CARRIER_WEBGPU
    try {
        std::shared_ptr<optimization::FrontierReadback> pending;
        {
            std::lock_guard lock(service_mutex);
            auto& ctx=context();
            const auto budget=WorkspaceBudget::automatic(plan->optimizations);
            if(stats.frontier_idle_bytes>budget/8) {ctx.frontier_pool.clear();stats.frontier_idle_bytes=0;}
            for(auto it=ctx.frontier_pool.begin();it!=ctx.frontier_pool.end();++it) {
                if((*it)->random_bytes==randoms.size_bytes() && (*it)->scratch_bytes==scratch &&
                   (*it)->bytes==key_bytes && (*it)->policy==plan->optimizations) {
                    pending=std::move(*it);ctx.frontier_pool.erase(it);
                    stats.frontier_idle_bytes-=pending->lease.bytes();break;
                }
            }
            if(!pending) {
                auto lease=WorkspaceBudget::try_reserve(bytes,bytes,plan->optimizations);
                if(!lease) {ctx.frontier_pool.clear();stats.frontier_idle_bytes=0;lease=WorkspaceBudget::try_reserve(bytes,bytes,plan->optimizations);}
                if(!lease)return {};
                pending=std::make_shared<optimization::FrontierReadback>();pending->lease=std::move(lease);
            }
            pending=optimization::ResidentGpuFrontier::submit(ctx,stats,frontier_shader,std::move(plan),randoms,shots,indexed,std::move(pending));
        }
        // Poll without holding the GPU service across a blocking wait. Each
        // request owns its writable buffers until map completion and unmap.
        while(!pending->mapping->done.load(std::memory_order_acquire)) {
            {std::lock_guard lock(service_mutex);context().device->poll(false,nullptr);context().check();}
            std::unique_lock lock(pending->mapping->mutex);
            pending->mapping->ready.wait_for(lock,std::chrono::microseconds(100),[&]{return pending->mapping->done.load(std::memory_order_acquire);});
        }
        std::lock_guard lock(service_mutex);context().check();
        if(pending->mapping->status!=WGPUMapAsyncStatus_Success)throw std::runtime_error("GPU frontier readback failed");
        std::vector<std::uint32_t> result(pending->bytes/4);
        std::copy_n(static_cast<const std::uint32_t*>(pending->staging->getConstMappedRange(0,pending->bytes)),result.size(),result.begin());
        pending->staging->unmap();stats.download_bytes+=pending->bytes;
        const auto idle_limit=WorkspaceBudget::automatic(pending->policy)/8;
        if(pending->lease.bytes()<=idle_limit && stats.frontier_idle_bytes<=idle_limit-pending->lease.bytes() && context().frontier_pool.size()<2) {
            const auto retained=pending->lease.bytes();pending->plan.reset();context().frontier_pool.push_back(std::move(pending));stats.frontier_idle_bytes+=retained;
        }
        return result;
    } catch(const GpuUnavailable&) {if(is_gpu_backend(backend))throw;return {};}
#else
    if(is_gpu_backend(backend))throw GpuUnavailable("WebGPU disabled at build time");
    return {};
#endif
}

std::optional<std::vector<std::uint32_t>> ComputeExecutor::sample_table(std::uint32_t qubits,
    std::span<const std::uint32_t> topology,std::span<const Real> probabilities,
    std::span<const Real> random,std::uint32_t shots,bool indexed_draws,std::optional<std::uint64_t> seed,bool histogram,optimization::Policy policy,std::span<const std::uint32_t> shot_seeds) {
    (void)indexed_draws;(void)histogram;
    const auto backend=selected();if(backend==ComputeBackend::cpu) return {};
    if(!qubits || qubits>std::numeric_limits<std::uint32_t>::max()-31 || !shots || topology.size()<std::size_t(qubits)*3 ||
       std::uint64_t(topology.size())+qubits+7>std::numeric_limits<std::uint32_t>::max() || probabilities.empty() || probabilities.size()>std::numeric_limits<std::uint32_t>::max() ||
       (!seed && shot_seeds.empty() && random.size()!=std::size_t(shots)*qubits) || (seed && !random.empty()) || random.size()>std::numeric_limits<std::uint32_t>::max() ||
       std::size_t(shots)*((qubits+31)/32+1)>std::numeric_limits<std::uint32_t>::max()-1)
        throw std::invalid_argument("Invalid GPU sampling shape or shader address range");
    if(!shot_seeds.empty() && (shot_seeds.size()!=std::size_t(shots)*4 || shot_seeds.size()>std::numeric_limits<std::uint32_t>::max() || seed || !random.empty()))throw std::invalid_argument("Invalid per-shot GPU seed shape");
    for(std::uint32_t bit=0;bit<qubits;++bit) {
        const auto offset=topology[bit*3],depth=topology[bit*3+1],list=topology[bit*3+2];
        if(depth>30 || std::uint64_t(offset)+(1u<<(depth+1))>probabilities.size() || std::uint64_t(list)+depth>topology.size())
            throw std::invalid_argument("Invalid GPU sampling topology");
        for(std::uint32_t i=0;i<depth;++i) if(topology[list+i]<=bit || topology[list+i]>=qubits)
            throw std::invalid_argument("GPU sampling prefix dependency is not available");
    }
    for(auto p:probabilities) if(!std::isfinite(p)||p<0 || p>1) throw std::invalid_argument("Invalid GPU probability");
    for(auto u:random) if(!std::isfinite(u)||u<0 || u>=1) throw std::invalid_argument("Invalid GPU random value");
    if(!optimization::GpuSamplingTable::enabled(policy)) {
        std::vector<Real> generated;
        if(!shot_seeds.empty()) {
            generated.resize(std::size_t(shots)*qubits);
            for(std::size_t i=0;i<shots;++i) {
                optimization::IndexedShotStream rng({shot_seeds[4*i],shot_seeds[4*i+1],shot_seeds[4*i+2],shot_seeds[4*i+3]});
                for(std::size_t q=0;q<qubits;++q)generated[i*qubits+q]=Real(rng.next()>>8)*0x1p-24f;
            }
            random=generated;
        }
        return optimization::GpuSamplingTable::reference(qubits,topology,probabilities,random,shots,indexed_draws,seed,histogram);
    }
    if(backend==ComputeBackend::automatic && (shots<256 || std::size_t(shots)*qubits<262144)) return {};
#ifdef CARRIER_WEBGPU
    try {std::lock_guard lease(sampling_mutex);std::unique_lock lock(service_mutex);return context().run_sampling(qubits,topology,probabilities,random,shots,indexed_draws,seed,histogram,policy,shot_seeds,lock);}
    catch(const std::exception&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");
    return {};
#endif
}

}

namespace carrier {
std::optional<Complex> ComputeExecutor::sliced(const ConditionedComputeGraph& graph,std::int64_t* binary_exponent) {
    if(binary_exponent) *binary_exponent=0;
    const auto backend=selected(graph.optimizations);if(backend==ComputeBackend::cpu) return {};
    if(backend==ComputeBackend::automatic && graph.cells<32768) return {};
    ProgressScope progress("gpu.sliced_call");
#ifdef CARRIER_WEBGPU
    try {
        std::lock_guard lease(sliced_mutex);
        return optimization::GpuTopologyPreparation{}.execute(std::span(&graph,1),service_mutex,
            [](const auto& source){webgpu_detail::ConditionedExecutor::prepare(source);},[&](auto& lock){
        auto& ctx=context();ctx.check();
        if(!ctx.sliced_executor) ctx.sliced_executor=std::make_unique<webgpu_detail::ConditionedExecutor>(*ctx.device,*ctx.queue,[&ctx]{ctx.check();},stats.adapter);
        webgpu_detail::ConditionedExecutor::ScopedWaits waits(*ctx.sliced_executor,
            [&]{ctx.wait_submitted(lock);},[&](auto ready){ctx.wait_ready(lock,ready);});
        return ctx.sliced_executor->execute(graph,stats,binary_exponent,backend==ComputeBackend::hybrid);
        });
    } catch(const GpuUnavailable&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    (void)graph;
    if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");
    return {};
#endif
}
}

namespace carrier {
std::optional<std::vector<std::array<Real,4>>> ComputeExecutor::conditional_pairs(std::span<const Real> input,std::uint32_t width,bool lazy) {
    const auto backend=selected();if(backend==ComputeBackend::cpu) return {};
    if((!lazy && width!=4) || (lazy && (width<13 || (width-5)%8!=0)) || input.empty() || input.size()%width || input.size()>std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid GPU conditional tile");
    for(auto value:input) if(!std::isfinite(value) || std::abs(value)>1e15f) return {};
    if(backend==ComputeBackend::automatic && input.size()/width<32) return {};
#ifdef CARRIER_WEBGPU
    try {
        static optimization::ConditionalGpuCoalescer requests;
        auto result=requests.execute(input,width,lazy,[](const auto& values,auto width,bool lazy) {
            std::shared_ptr<Context::ConditionalReadback> pending;
            {std::lock_guard lock(service_mutex);pending=context().submit_conditionals(values,width,lazy);}
            while(!pending->mapping->done.load(std::memory_order_acquire)) {
                {std::lock_guard lock(service_mutex);context().device->poll(false,nullptr);context().check();}
                std::unique_lock lock(pending->mapping->mutex);
                pending->mapping->ready.wait_for(lock,std::chrono::microseconds(100),[&]{return pending->mapping->done.load(std::memory_order_acquire);});
            }
            std::lock_guard lock(service_mutex);context().check();
            if(pending->mapping->status!=WGPUMapAsyncStatus_Success)throw std::runtime_error("WebGPU conditional readback failed");
            const auto bytes=pending->rows*16;
            std::vector<std::array<Real,4>> result(pending->rows);
            std::copy_n(static_cast<const std::array<Real,4>*>(pending->readback->getConstMappedRange(0,bytes)),pending->rows,result.begin());
            pending->readback->unmap();stats.download_bytes+=bytes;
            // Return only completed, unmapped buffers; another request never
            // observes a writable arena still owned by an in-flight dispatch.
            if(context().conditional_pool.size()<2)context().conditional_pool.push_back(std::move(pending));
            return result;
        });
        for(const auto& row:result) for(auto value:row) if(!std::isfinite(value) || std::abs(value)>=1e30f) return {};
        return result;
    } catch(const GpuUnavailable&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");
    return {};
#endif
}
}

namespace carrier {
std::optional<std::vector<Complex>> ComputeExecutor::sliced_many(const ConditionedComputeGraph& graph) {
    const auto backend=selected(graph.optimizations);if(backend==ComputeBackend::cpu) return {};
    if(backend==ComputeBackend::automatic && graph.cells<32768) return {};
    ProgressScope progress("gpu.sliced_batch_call");
#ifdef CARRIER_WEBGPU
    try {
        std::lock_guard lease(sliced_mutex);
        return optimization::GpuTopologyPreparation{}.execute(std::span(&graph,1),service_mutex,
            [](const auto& source){webgpu_detail::ConditionedExecutor::prepare(source);},[&](auto& lock){
        auto& ctx=context();ctx.check();
        if(!ctx.sliced_executor) ctx.sliced_executor=std::make_unique<webgpu_detail::ConditionedExecutor>(*ctx.device,*ctx.queue,[&ctx]{ctx.check();},stats.adapter);
        webgpu_detail::ConditionedExecutor::ScopedWaits waits(*ctx.sliced_executor,
            [&]{ctx.wait_submitted(lock);},[&](auto ready){ctx.wait_ready(lock,ready);});
        return ctx.sliced_executor->execute_many(graph,stats,backend==ComputeBackend::hybrid);
        });
    } catch(const GpuUnavailable&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    (void)graph;if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");return {};
#endif
}
}

namespace carrier {
std::optional<std::vector<std::vector<Complex>>> ComputeExecutor::sliced_pipeline(std::span<const ConditionedComputeGraph> graphs) {
    const bool outside=std::all_of(graphs.begin(),graphs.end(),[](const auto& graph){return graph.optimizations.enabled("0064");});
    const auto backend=selected(optimization::Policy{}.with("0064",outside));if(backend==ComputeBackend::cpu) return {};
    if(backend==ComputeBackend::automatic && std::any_of(graphs.begin(),graphs.end(),[](const auto& graph){return graph.cells<32768;})) return {};
    ProgressScope progress("gpu.sliced_pipeline_call");
#ifdef CARRIER_WEBGPU
    try {
        std::lock_guard lease(sliced_mutex);
        return optimization::GpuTopologyPreparation{}.execute(graphs,service_mutex,
            [](const auto& graph){webgpu_detail::ConditionedExecutor::prepare(graph);},[&](auto& lock){
        auto& ctx=context();ctx.check();
        if(!ctx.sliced_executor) ctx.sliced_executor=std::make_unique<webgpu_detail::ConditionedExecutor>(*ctx.device,*ctx.queue,[&ctx]{ctx.check();},stats.adapter);
        webgpu_detail::ConditionedExecutor::ScopedWaits waits(*ctx.sliced_executor,
            [&]{ctx.wait_submitted(lock);},[&](auto ready){ctx.wait_ready(lock,ready);});
        return ctx.sliced_executor->execute_pipeline(graphs,stats,backend==ComputeBackend::hybrid);
        });
    } catch(const GpuUnavailable&) {if(is_gpu_backend(backend)) throw;return {};}
#else
    (void)graphs;if(is_gpu_backend(backend)) throw std::runtime_error("WebGPU disabled at build time");return {};
#endif
}
}

namespace carrier {
std::shared_ptr<ObservablePrefixResult> ComputeExecutor::submit_observable_prefix(std::span<const Real> z,std::span<const Real> readout,unsigned width,bool prepare_readback){
 const auto backend=selected();if(backend==ComputeBackend::cpu)return {};
 if(!width || width>4096 || z.empty() || z.size()!=readout.size() || z.size()%width || z.size()>std::numeric_limits<std::uint32_t>::max())throw std::invalid_argument("observable prefix batch shape mismatch");
#ifdef CARRIER_WEBGPU
 try{std::lock_guard lock(service_mutex);auto& ctx=context();return ctx.observable_prefix_executor.submit(ctx,stats,observable_prefix_shader,z,readout,width,prepare_readback);}
 catch(const GpuUnavailable&){if(is_gpu_backend(backend))throw;return {};}
#else
 if(is_gpu_backend(backend))throw GpuUnavailable("WebGPU disabled at build time");return {};
#endif
}
std::vector<Real> ComputeExecutor::collect_observable_prefix(const std::shared_ptr<ObservablePrefixResult>& ticket){
#ifdef CARRIER_WEBGPU
 auto pending=std::dynamic_pointer_cast<webgpu_detail::PrefixResult>(ticket);if(!pending)throw std::invalid_argument("invalid observable ticket");
 {std::lock_guard lock(service_mutex);if(pending->complete)return pending->host;if(pending->reading)throw std::invalid_argument("concurrent collection of one observable ticket");
  auto& ctx=context();if(!pending->readback_prepared){wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=ctx.device->createCommandEncoder(ed);encoder->copyBufferToBuffer(*pending->output,0,*pending->staging,0,pending->bytes);
  wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command=encoder->finish(cd);auto raw=*command;ctx.queue->submit(1,&raw);ctx.check();}pending->mapping=std::make_shared<webgpu_detail::PrefixResult::Mapping>();pending->reading=true;
  wgpu::BufferMapCallbackInfo cb=wgpu::Default;cb.mode=wgpu::CallbackMode::AllowSpontaneous;cb.userdata1=new std::shared_ptr<webgpu_detail::PrefixResult::Mapping>(pending->mapping);
  cb.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*){std::unique_ptr<std::shared_ptr<webgpu_detail::PrefixResult::Mapping>> owner(static_cast<std::shared_ptr<webgpu_detail::PrefixResult::Mapping>*>(data));auto& m=**owner;m.status=status;m.done.store(true,std::memory_order_release);m.ready.notify_all();};
  pending->staging->mapAsync(wgpu::MapMode::Read,0,pending->bytes,cb);
 }
 // Other engine clients may submit while this ticket waits for its map callback.
 while(!pending->mapping->done.load(std::memory_order_acquire)){
  {std::lock_guard lock(service_mutex);context().device->poll(false,nullptr);context().check();}
  std::unique_lock lock(pending->mapping->mutex);pending->mapping->ready.wait_for(lock,std::chrono::microseconds(100),[&]{return pending->mapping->done.load(std::memory_order_acquire);});
 }
 std::lock_guard lock(service_mutex);pending->reading=false;if(pending->mapping->status!=WGPUMapAsyncStatus_Success)throw std::runtime_error("observable GPU readback failed");
 const auto* values=static_cast<const Real*>(pending->staging->getConstMappedRange(0,pending->bytes));pending->host.assign(values,values+pending->count);pending->staging->unmap();pending->complete=true;stats.download_bytes+=pending->bytes;return pending->host;
#else
 (void)ticket;throw GpuUnavailable("WebGPU disabled at build time");
#endif
}
std::optional<std::vector<Real>> ComputeExecutor::observable_prefix(std::span<const Real> z,std::span<const Real> readout){
 auto ticket=submit_observable_prefix(z,readout,z.size(),true);if(!ticket)return {};return collect_observable_prefix(ticket);
}
#include "common/execution/webgpu/resident_backend.hpp"

}
