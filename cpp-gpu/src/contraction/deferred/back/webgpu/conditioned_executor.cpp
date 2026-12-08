#include "contraction/deferred/back/binary-scale/strategy.hpp"
#include "contraction/deferred/back/device-buffer-budget/strategy.hpp"
#include "contraction/deferred/back/gpu-demand/strategy.hpp"
#include "contraction/deferred/back/gpu-demand/batch_tuner.hpp"
#include "contraction/deferred/back/gpu-inflight-windows/strategy.hpp"
#include "contraction/individual/back/gpu-key-slice/strategy.hpp"
#include "contraction/deferred/back/gpu-dependency/strategy.hpp"
#include "contraction/deferred/back/gpu-metadata-scratch/proxy.hpp"
#include "contraction/deferred/back/gpu-prepare/proxy.hpp"
#include "contraction/deferred/back/gpu-prepare/packing.hpp"
#include "contraction/deferred/back/gpu-prepare/bindings.hpp"
#include "contraction/deferred/back/gpu-uniform/strategy.hpp"
#include "contraction/deferred/back/gpu-constants/proxy.hpp"
#include "contraction/deferred/back/gpu-outer/strategy.hpp"
#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "contraction/deferred/back/webgpu/conditioned_executor.hpp"
#include "dense_shader.hpp"
#include "carrier/common/execution/progress.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <memory>
#include <numeric>
#include <unordered_map>

#include <cstring>
#include <span>
#include <limits>
#include <cmath>
#include <thread>
#include <chrono>
#include <future>
#include <deque>
#include <map>
#include "carrier/common/execution/workspace_budget.hpp"
namespace carrier::webgpu_detail {
namespace {
constexpr std::size_t header=16,node_words=13;
using Packed=optimization::PackedConditionedGraph;
const Packed& prepared_graph(const ConditionedComputeGraph& graph) {
    thread_local optimization::PreparedGpuTopology<Packed> cache;
    return cache.get(graph,[&]{return optimization::pack_sliced_graph(graph);});
}

}
struct ConditionedExecutor::State {
    struct Plan {ConditionedComputeGraph shape;Packed packed;std::uint32_t id=0;};
    optimization::PreparedGpuPlans<Plan> plans;
    optimization::GpuConstantPool pool;
    std::vector<std::uint32_t> previous_rows,signature;
    optimization::GpuMetadataScratch scratch;
    std::vector<std::vector<std::uint32_t>> tags,patterns;
    std::vector<std::vector<unsigned char>> filled;

};
void ConditionedExecutor::prepare(const ConditionedComputeGraph& graph){
    ProgressScope progress("cpu.gpu.topology_prepare");(void)prepared_graph(graph);
}
ConditionedExecutor::~ConditionedExecutor()=default;
ConditionedExecutor::ConditionedExecutor(wgpu::Device device,wgpu::Queue queue,std::function<void()> check,std::string_view adapter)
    :state_(std::make_unique<State>()),device_(device),queue_(queue),check_(std::move(check)) {
    ProgressScope progress("gpu.sliced.initialize");
    memory_budget_=GpuMemoryBudget::detect(adapter);
    if(memory_budget_.total && !memory_budget_.usable)throw GpuUnavailable("No free GPU memory available");
    ProgressScope::note("gpu.memory_budget",[&](auto& log){
        log<<" source="<<memory_budget_.source<<" total_bytes="<<memory_budget_.total
           <<" free_bytes="<<memory_budget_.free<<" usable_bytes="<<memory_budget_.usable;
    });
    wgpu::Limits limits=wgpu::Default;
    if(device_.getLimits(&limits)!=wgpu::Status::Success) throw GpuUnavailable("WebGPU device limits unavailable");
    binding_limit_=std::min<std::uint64_t>(limits.maxStorageBufferBindingSize,limits.maxBufferSize);
    buffer_limit_=std::min<std::uint64_t>(limits.maxBufferSize,std::numeric_limits<std::uint32_t>::max());
    wgpu::BindGroupLayoutEntry entries[7];for(auto& e:entries) {
        e=wgpu::Default;
        e.sampler.type=wgpu::SamplerBindingType::BindingNotUsed;
        e.texture.sampleType=wgpu::TextureSampleType::BindingNotUsed;
        e.storageTexture.access=wgpu::StorageTextureAccess::BindingNotUsed;
    }
    for(std::uint32_t i=0;i<7;++i) {entries[i].binding=i;entries[i].visibility=wgpu::ShaderStage::Compute;entries[i].buffer.type=wgpu::BufferBindingType::Storage;}
    entries[1].buffer.type=entries[2].buffer.type=wgpu::BufferBindingType::ReadOnlyStorage;
    entries[3].buffer.type=wgpu::BufferBindingType::Uniform;entries[3].buffer.hasDynamicOffset=true;entries[3].buffer.minBindingSize=32;
    wgpu::BindGroupLayoutDescriptor ld=wgpu::Default;ld.entryCount=7;ld.entries=entries;
    layout_=device_.createBindGroupLayout(ld);
    wgpu::PipelineLayoutDescriptor pd=wgpu::Default;WGPUBindGroupLayout raw=*layout_;pd.bindGroupLayoutCount=1;pd.bindGroupLayouts=&raw;
    wgpu::raii::PipelineLayout pipeline_layout=device_.createPipelineLayout(pd);
    wgpu::ShaderSourceWGSL source=wgpu::Default;source.code=wgpu::StringView(sliced_shader);
    wgpu::ShaderModuleDescriptor sd=wgpu::Default;sd.nextInChain=&source.chain;
    auto shader=ProgressScope::run("gpu.sliced.shader_module",[&]{return wgpu::raii::ShaderModule(device_.createShaderModule(sd));});check_();
    auto pipeline=[&](const char* entry) {
        const auto stage=std::string("gpu.sliced.pipeline.")+entry;
        ProgressScope progress(stage.c_str());
        wgpu::ComputePipelineDescriptor d=wgpu::Default;d.layout=*pipeline_layout;d.compute.module=*shader;d.compute.entryPoint=wgpu::StringView(entry);
        auto result=device_.createComputePipeline(d);check_();return result;
    };
    large_=pipeline("large");small_=pipeline("small");finish_=pipeline("finish");outer_step_=pipeline("outer_step");outer_finish_=pipeline("outer_finish");
    result_=buffer(16,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);
}
wgpu::raii::Buffer ConditionedExecutor::buffer(std::size_t bytes,wgpu::BufferUsage usage) {
    wgpu::BufferDescriptor d=wgpu::Default;d.size=bytes;d.usage=usage;auto result=device_.createBuffer(d);check_();return result;
}
void ConditionedExecutor::wait_complete() {
    if(completed_==submitted_)return;
    if(wait_submitted_)wait_submitted_();
    else {device_.poll(true,nullptr);check_();}
    completed_=submitted_;
}
bool ConditionedExecutor::reserve(wgpu::raii::Buffer& b,std::size_t& capacity,std::size_t bytes,wgpu::BufferUsage usage) {
    if(capacity>=bytes) return false;
    if(capacity) {
        ProgressScope::run("gpu.sliced.buffer_resize_wait",[&]{wait_complete();});
        bindings_.clear();
    }
    b=wgpu::raii::Buffer{};capacity=bytes;b=buffer(capacity,usage);++generation_;return true;
}
Complex ConditionedExecutor::execute(const ConditionedComputeGraph& graph,ComputeStatistics& stats,std::int64_t* binary_exponent,bool hybrid) {
    if(graph.key_count!=1) throw std::invalid_argument("scalar sliced query requires one key");
    if(!binary_exponent) return execute_many(graph,stats,hybrid).front();
    try {submit(graph,stats,0,hybrid);return collect(0,binary_exponent).front();}
    catch(...) {drain();throw;}
}
std::vector<Complex> ConditionedExecutor::execute_many(const ConditionedComputeGraph& graph,ComputeStatistics& stats,bool hybrid) {
    return execute_pipeline(std::span(&graph,1),stats,hybrid).front();
}
std::vector<std::vector<Complex>> ConditionedExecutor::execute_pipeline(std::span<const ConditionedComputeGraph> graphs,ComputeStatistics& stats,bool hybrid) {
    return optimization::GpuKeyConditioningBatch{}.execute(graphs,[&](auto batch){return execute_prepared_pipeline(batch,stats,hybrid);});
}
std::vector<std::vector<Complex>> ConditionedExecutor::execute_prepared_pipeline(std::span<const ConditionedComputeGraph> graphs,ComputeStatistics& stats,bool hybrid) {
    return optimization::GpuInflightWindow::execute(graphs,readbacks_.size(),stats,
        [&](const auto& graph,std::size_t slot){submit(graph,stats,slot,hybrid);},
        [&](std::size_t slot){return collect(slot);},[&]{drain();});
}
void ConditionedExecutor::drain() noexcept {
    // Finish callbacks before any slot can be recycled after a failed query.
    device_.poll(true,nullptr);
    for(auto& slot:readbacks_) if(slot.mapping) {
        // Queue completion and delivery of a spontaneous callback need not be
        // observed in the same instant. Never recycle a still-pending mapping.
        while(!slot.mapping->done.load(std::memory_order_acquire)) {
            device_.poll(false,nullptr);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        if(slot.mapping->status==WGPUMapAsyncStatus_Success) slot.buffer->unmap();
        slot.mapping.reset();
    }
    completed_=submitted_;
    state_->signature.clear();state_->filled.clear();state_->tags.clear();
    state_->pool.uploaded=0;previous_meta_.clear();previous_uniforms_.clear();
}
std::vector<Complex> ConditionedExecutor::collect(std::size_t index,std::int64_t* binary_exponent) {
    auto& slot=readbacks_[index];
    {
    ProgressScope progress("gpu.sliced.readback_wait");
    if(wait_ready_)wait_ready_([&]{return slot.mapping->done.load(std::memory_order_acquire);});
    else while(!slot.mapping->done.load(std::memory_order_acquire)) {
        device_.poll(false,nullptr);check_();
        if(!slot.mapping->done.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    }
    ProgressScope progress("gpu.sliced.readback_decode");
    if(slot.mapping->status!=WGPUMapAsyncStatus_Success) throw std::runtime_error("GPU sliced readback failed");
    const auto* mapped=static_cast<const std::array<Real,4>*>(slot.buffer->getConstMappedRange(0,slot.bytes));
    if(!mapped) throw std::runtime_error("GPU sliced mapped range unavailable");
    std::vector<std::array<Real,4>> values(mapped,mapped+slot.bytes/16);
    slot.buffer->unmap();slot.mapping.reset();check_();
    completed_=std::max(completed_,slot.submission);
    const optimization::FractionalScaleStrategy scaling(slot.optimizations);
    std::vector<Complex> result;result.reserve(values.size());
    for(std::size_t key=0;key<values.size();++key) {
        const auto& value=values[key];
        if(!std::isfinite(value[0])||!std::isfinite(value[1])||!std::isfinite(value[2])||std::abs(value[2])>2147483520.0f) throw std::runtime_error("GPU sliced contraction produced a non-finite value");
        ConditioningValue sum{{value[0],value[1]},std::int64_t(value[2])};
        if(!slot.cpu_sums.empty()) sum=scaling.add(sum,slot.cpu_sums[key]);
        if(binary_exponent) {*binary_exponent=sum.exponent;result.push_back(sum.value);}
        else {
            if(sum.exponent>std::numeric_limits<int>::max()) throw std::overflow_error("hybrid contraction exponent overflow");
            if(sum.exponent<std::numeric_limits<int>::min()) result.push_back({});
            else result.push_back({std::ldexp(sum.value.real,int(sum.exponent)),std::ldexp(sum.value.imag,int(sum.exponent))});
        }
    }
    return result;
}
void ConditionedExecutor::submit(const ConditionedComputeGraph& graph,ComputeStatistics& stats,std::size_t index,bool hybrid) {
    ProgressScope submission("gpu.sliced.submit");
    auto& slot=readbacks_[index];slot.cpu_sums.clear();slot.optimizations=graph.optimizations;
    const optimization::FractionalScaleStrategy scaling(graph.optimizations);
    auto& state=*state_;
    if(!graph.key_count || graph.inputs.empty() || graph.constants.empty() ||
       (graph.constant_rows.empty()?graph.constants.size()%graph.key_count!=0:graph.constant_rows.size()!=graph.inputs.size()*graph.key_count))
        throw std::invalid_argument("Invalid GPU constant rows");
    for(auto value:graph.constants) if(!std::isfinite(value.real)||!std::isfinite(value.imag)) throw std::invalid_argument("Non-finite sliced GPU constant");
    const auto stride=graph.constants.size()/graph.key_count;
    std::vector<std::uint32_t> sources; sources.reserve(graph.inputs.size()*graph.key_count);
    for(std::size_t key=0;key<graph.key_count;++key) for(std::size_t i=0;i<graph.inputs.size();++i) {
        const auto offset=graph.constant_rows.empty()?key*stride+graph.inputs[i].constant:graph.constant_rows[key*graph.inputs.size()+i];
        if(std::uint64_t(offset)+graph.inputs[i].constant_size>graph.constants.size() || (graph.constant_rows.empty() && std::uint64_t(graph.inputs[i].constant)+graph.inputs[i].constant_size>stride)) throw std::invalid_argument("GPU constant row outside source");
        sources.push_back(offset);
    }
    const auto plan=ProgressScope::run("cpu.gpu.plan_prepare",[&]{return state.plans.get(graph,stats,[&]{return prepared_graph(graph);});});
    const auto nodes=graph.inputs.size()+graph.steps.size();
    const auto& sizes=plan->packed.sizes;const auto& dependencies=plan->packed.dependencies;
    const auto planning_limit=optimization::DeviceBufferBudget(graph.optimizations).limit(binding_limit_);
    const auto slice_bytes=std::uint64_t(graph.cells)*16;
    if(slice_bytes>binding_limit_ || std::uint64_t(graph.key_count)*16>binding_limit_)
        throw GpuUnavailable("GPU lane or result exceeds device storage binding size");
    // Keep long-lived sessions bounded. A larger current query can grow the
    // pool, but old boundary variants are evicted before they crowd out a lane.
    const auto constant_limit=std::min<std::uint64_t>(binding_limit_,
        std::max<std::uint64_t>(binding_limit_/16,graph.constants.size()*8))/8;
    const auto rows=ProgressScope::run("cpu.gpu.constants_prepare",[&]{return state.pool.prepare(graph,sources,constant_limit);});
    const auto slices=1u<<graph.cut_count;
    if(std::uint64_t(slices)*graph.key_count>std::numeric_limits<std::uint32_t>::max()) throw GpuUnavailable("GPU key/slice lane range exceeded");
    const std::uint32_t assignments=slices*graph.key_count;
    const optimization::GpuUniformLanes uniform_strategy(graph.optimizations);
    auto key_patterns=ProgressScope::run("cpu.gpu.key_patterns",[&]{return optimization::GpuKeyPatterns(graph,rows,state.previous_rows,sizes,dependencies,uniform_strategy);});
    auto& uniform=key_patterns.uniform;const auto& changed=key_patterns.changed;
    auto& patterns=key_patterns.patterns;const auto& representatives=key_patterns.representatives;
    const auto& slots=key_patterns.slots;const auto& full_bytes=key_patterns.full_bytes;
    using Lane=ConditioningLane;
    const auto outer_strategy=ProgressScope::run("cpu.gpu.outer_plan",[&]{return optimization::GpuOuterContraction(graph,dependencies,slots,full_bytes,slices,assignments,planning_limit);});
    const auto& lane_ends=outer_strategy.lane_ends;const auto& needed=outer_strategy.needed;
    const auto use_outer=outer_strategy.use_outer;const auto outer_bytes=outer_strategy.outer_bytes;
    const auto total=use_outer?lane_ends.back():assignments;
    const optimization::ConditioningSchedule schedule(graph.optimizations);
    auto lane_at=[&](std::size_t ordinal) {
        if(!use_outer) {const auto raw=std::uint32_t(ordinal)&(slices-1);return Lane{schedule.ordinal(raw),std::uint32_t(ordinal)>>graph.cut_count,0};}
        return outer_strategy.lane<Lane>(ordinal,graph,dependencies,representatives,schedule);
    };
    const auto base_words=plan->packed.meta.size()+std::uint64_t(graph.inputs.size()+nodes)*graph.key_count;
    // The arena can span many bindings, while each auxiliary buffer still
    // obeys its own binding limit. Reserve their worst-case resident footprint.
    const auto metadata_bound=std::min<std::uint64_t>(planning_limit,4*(base_words+65535*(nodes+(use_outer?2:0))));
    const auto constants_bound=std::min<std::uint64_t>(binding_limit_,std::max<std::uint64_t>({4096,constants_capacity_*2,state.pool.constants.size()*8}));
    const auto auxiliary_bytes=planning_limit+std::max<std::uint64_t>(outer_capacity_,outer_bytes)
        +constants_bound+std::max<std::uint64_t>(meta_capacity_,metadata_bound)
        +std::max<std::uint64_t>(result_capacity_,std::uint64_t(graph.key_count)*16)
        +std::max<std::uint64_t>(readbacks_[0].capacity,std::uint64_t(graph.key_count)*16)
        +std::max<std::uint64_t>(readbacks_[1].capacity,std::uint64_t(graph.key_count)*16)+8192;
    const auto arena_budget=memory_budget_.usable?
        (memory_budget_.usable>auxiliary_bytes?memory_budget_.usable-auxiliary_bytes:0):planning_limit;
    if(!arena_budget || arena_budget<slice_bytes)throw GpuUnavailable("GPU memory budget cannot hold one lane and auxiliary buffers");
    const optimization::GpuDemand demand(graph.optimizations,total,slice_bytes,base_words,nodes,use_outer,planning_limit,arena_budget);
    // A uniform arena row cannot be read through a different bank binding.
    // Full-table memoization still shares identical values across all banks.
    if(demand.banks()>1)std::fill(uniform.begin(),uniform.end(),false);
    const auto batch=demand.batch;
    optimization::GpuBatchTuner batch_tuner(batch,demand.bank_lanes(),
        optimization::GpuBatchTuner::adaptive(std::getenv("CARRIER_GPU_BATCH_MODE")));
    std::size_t batches=0,gpu_lanes=0;
    const auto staging_budget=std::max<std::size_t>(4096,WorkspaceBudget::automatic(graph.optimizations)/64);
    optimization::GpuInflightWindow inflight(graph.optimizations,staging_budget,
        optimization::GpuInflightWindow::configured_limit(std::getenv("CARRIER_GPU_INFLIGHT_SUBMISSIONS")));
    const auto dependency_memo=ProgressScope::run("cpu.gpu.dependency_memo",[&]{
        return optimization::GpuDependencyMemo(graph,sizes,slots,full_bytes,uniform,assignments,batch,planning_limit,use_outer);
    });
    const auto& modes=dependency_memo.modes;const auto& offsets=dependency_memo.offsets;
    const auto cache_bytes=dependency_memo.cache_bytes;
    std::vector<std::uint32_t> signature{plan->id,state.pool.epoch,std::uint32_t(batch),graph.key_count,std::uint32_t(use_outer),std::uint32_t(schedule.gray()),std::uint32_t(uniform_strategy.enabled()),std::uint32_t(optimization::GpuProgram(graph.optimizations).enabled()),std::uint32_t(dependency_memo.enabled()),std::uint32_t(graph.optimizations.enabled("0094")),std::uint32_t(graph.optimizations.enabled("0147"))};
    signature.push_back(std::uint32_t(scaling.separated()));
    signature.push_back(std::uint32_t(demand.bank_lanes()));
    signature.push_back(std::uint32_t(demand.banks()));
    for(std::size_t node=0;node<nodes;++node) {signature.push_back(modes[node]);signature.push_back(offsets[node]);signature.push_back(representatives[node].size());}
    const bool same=signature==state.signature;
    std::vector<std::vector<unsigned char>> filled;
    std::vector<std::vector<std::uint32_t>> tags;
    dependency_memo.restore(same,dependencies,slots,representatives,changed,state.patterns,state.filled,state.tags,batch,filled,tags);
    const auto scratch=state.scratch.acquire(graph.optimizations);
    auto& meta=scratch->metadata;meta=plan->packed.meta;meta[6]=graph.key_count;meta[10]=use_outer;meta[11]=schedule.gray();
    for(std::size_t i=0;i<graph.inputs.size();++i) {
        meta[header+i*node_words+5]=meta.size();
        for(std::size_t key=0;key<graph.key_count;++key) meta.push_back(rows[key*graph.inputs.size()+i]);
    }
    const auto lane_words=meta.size();
    if(use_outer) {meta[7]=lane_words;meta.resize(meta.size()+batch*2);}
    for(std::size_t node=0;node<nodes;++node) {
        const auto b=header+node*node_words;meta[b+8]=offsets[node];meta[b+9]=uniform[node];meta[b+10]=dependencies[node];meta[b+11]=modes[node];meta[b+12]=meta.size();
        meta.insert(meta.end(),patterns[node].begin(),patterns[node].end());
    }
    const auto actions=meta.size();
    meta.resize(actions+nodes*batch);
    std::uint64_t cache_hits=0,reused_cells=0,dispatch_count=0;
    std::size_t skipped=0;
    const auto& blocks=scratch->blocks(signature,sizes,modes,uniform,graph.optimizations);
    ConditioningWorkQueue work(total,graph.optimizations);
    auto wave_started=std::chrono::steady_clock::now();std::size_t wave_lanes=0;
    const auto cpu_workers=hybrid?HybridConditioning::workers(graph,total>batch?total-batch:0):0;
    CpuConditioningResult cpu;
    std::future<CpuConditioningResult> cpu_task;
    // On failure stop new CPU claims before the future joins its current lanes.
    struct CancelWork {ConditioningWorkQueue& work;~CancelWork() {work.cancel();}} cancel{work};
    // Metadata belongs only to the currently claimed GPU range. CPU ranges may
    // lie between GPU ranges; global ordinals preserve Gray-code assignments.
    ProgressScope::note("gpu.sliced.work_plan",[&](auto& log) {
        log<<" assignments="<<assignments<<" effective_lanes="<<total<<" batch_lanes="<<batch_tuner.batch()<<" batch_capacity="<<batch
           <<" arena_capacity_bytes="<<demand.arena_bytes()<<" outer="<<use_outer<<" cpu_workers="<<cpu_workers
           <<" arena_bank_capacity="<<demand.banks()<<" bank_lanes="<<demand.bank_lanes()
           <<" auxiliary_budget_bytes="<<auxiliary_bytes<<" binding_limit_bytes="<<planning_limit
           <<" inflight_submissions="<<inflight.limit()<<" staging_budget_bytes="<<inflight.budget();
    });
    std::size_t next_report=0,completed_lanes=0;
    bool first_queue_wait=true;
    const auto execution_started=std::chrono::steady_clock::now();
    for(;;) {
        const auto batch_started=std::chrono::steady_clock::now();
        const auto [begin_ordinal,end_ordinal]=work.take(batch_tuner.batch());
        const auto active=end_ordinal-begin_ordinal;
        const bool final=active==0;
        if(final && cpu_task.valid()) {
            cpu=ProgressScope::run("cpu.gpu.hybrid_join",[&]{
                if(wait_ready_)wait_ready_([&]{return cpu_task.wait_for(std::chrono::seconds(0))==std::future_status::ready;});
                return cpu_task.get();
            });
            if(use_outer) {
                stats.upload_bytes+=optimization::GpuOuterContraction::upload(cpu,graph,dependencies,patterns,filled,offsets,lane_at,
                    [&](std::size_t offset,const auto& values){queue_.writeBuffer(*cache_,offset,values.data(),values.size()*16);});
            } else slot.cpu_sums=std::move(cpu.sums);
        }
        if(!final) {++batches;gpu_lanes+=active;wave_lanes+=active;
            std::fill(meta.begin()+actions,meta.end(),0u);
            if(use_outer) for(std::size_t lane=0;lane<active;++lane) {
                const auto info=lane_at(begin_ordinal+lane);
                meta[lane_words+lane*2]=info.assignment;meta[lane_words+lane*2+1]=info.key;
            }
            dependency_memo.actions(dependencies,patterns,uniform,sizes,needed,use_outer,begin_ordinal,active,batch,actions,lane_at,meta,filled,tags,cache_hits,reused_cells);
        }
        struct Dispatch {unsigned pipeline;std::uint32_t x,y,z,bank;};
        std::vector<Dispatch> dispatches;std::vector<std::uint32_t> uniforms;
        auto command=[&](unsigned pipeline,std::uint32_t x,std::uint32_t y,std::uint32_t z,std::array<std::uint32_t,8> values,bool skip=false) {
            if(skip) return;
            values[7]=std::uint32_t(!scaling.separated());
            const auto banks=pipeline<=2?(active+demand.bank_lanes()-1)/demand.bank_lanes():1;
            for(std::uint32_t bank=0;bank<banks;++bank) {
                auto local=values;auto dx=x,dy=y;
                if(pipeline<=2) {
                    const auto first=bank*demand.bank_lanes();
                    const auto count=std::min<std::uint64_t>(demand.bank_lanes(),active-first);
                    local[6]=first;local[3]=count;
                    if(pipeline==0)dx=std::min<std::uint64_t>(x,count);
                    if(pipeline==1)dy=std::min<std::uint64_t>(y,count);
                }
                uniforms.insert(uniforms.end(),local.begin(),local.end());uniforms.resize(uniforms.size()+56);
                dispatches.push_back({pipeline,dx,dy,z,bank});
            }
        };

        if(!final) for(auto [begin,end]:blocks) {
            const bool skip=uniform_strategy.skip(begin,end,modes,uniform,meta,actions,batch,active);
            if(skip) ++skipped;
            const auto groups=(sizes[begin]+127)/128;
            const std::array<std::uint32_t,8> params{begin,end,std::uint32_t(begin_ordinal),std::uint32_t(active),std::uint32_t(actions),std::uint32_t(batch),0,0};
            if(sizes[begin]<=128) command(0,optimization::GpuUniformLanes::lanes(uniform[begin],active),1,1,params,skip);
            else command(1,std::min(65535u,groups),optimization::GpuUniformLanes::lanes(uniform[begin],active),(groups+65534)/65535,params,skip);
        }
        if(!final && !use_outer) command(2,1,1,1,{0,0,std::uint32_t(begin_ordinal),std::uint32_t(active),std::uint32_t(actions),std::uint32_t(batch),0,0});
        if(use_outer && final) {
            outer_strategy.dispatch(graph,command);
        }
        if(dispatches.empty() && !final) continue;
        // Queue order makes submitted cache writes visible to subsequent submissions.
        // A failed pipeline drains its readbacks and invalidates these speculative tags.
        state.signature.clear();state.filled.clear();state.tags.clear();
        const auto result_bytes=std::size_t(graph.key_count)*16;
        if(result_capacity_<result_bytes) {result_=buffer(result_bytes,wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopySrc);result_capacity_=result_bytes;++generation_;}
        if(slot.capacity<result_bytes) {slot.buffer=buffer(result_bytes,wgpu::BufferUsage::MapRead|wgpu::BufferUsage::CopyDst);slot.capacity=result_bytes;}
        slot.bytes=result_bytes;
        const auto storage=wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst;
        const auto resident_banks=(batch_tuner.batch()+demand.bank_lanes()-1)/demand.bank_lanes();
        bool arena_changed=arenas_.size()!=resident_banks;
        if(!arena_changed)for(std::size_t bank=0;bank<arenas_.size();++bank)
            arena_changed=arena_changed || arena_capacities_[bank]!=demand.bank_bytes(bank);
        if(arena_changed) {
            // Release old banks only after prior commands have finished. This
            // fence occurs on a footprint change, never once per lane/batch.
            if(!arenas_.empty())ProgressScope::run("gpu.sliced.arena_resize_wait",[&]{wait_complete();});
            bindings_.clear();++generation_;
            // Keep already allocated banks when growing. On rollback release
            // only the excess banks after the completion fence above.
            arenas_.resize(resident_banks);arena_capacities_.resize(resident_banks);
            for(std::size_t bank=0;bank<resident_banks;++bank) {
                const auto bytes=demand.bank_bytes(bank);
                if(arena_capacities_[bank]!=bytes) {
                    arenas_[bank]=wgpu::raii::Buffer{};
                    arenas_[bank]=buffer(bytes,wgpu::BufferUsage::Storage);arena_capacities_[bank]=bytes;
                }
            }
        }
        reserve(cache_,cache_capacity_,demand.cache_bytes(cache_bytes),wgpu::BufferUsage::Storage|wgpu::BufferUsage::CopyDst);
        reserve(outer_,outer_capacity_,outer_bytes,wgpu::BufferUsage::Storage);
        const auto constants_bytes=state.pool.constants.size()*8;
        if(constants_capacity_<constants_bytes) {
            const auto growth=std::min<std::uint64_t>(binding_limit_,std::max<std::uint64_t>({4096,constants_capacity_*2,constants_bytes}));
            reserve(constants_,constants_capacity_,growth,storage);state.pool.uploaded=0;
        }
        if(reserve(meta_,meta_capacity_,meta.size()*4,storage)) previous_meta_.clear();
        // Uniform-buffer capacity does not bound native command-buffer count.
        // Keep unsubmitted passes below the driver's pool limit as well.
        const auto command_capacity=std::min<std::size_t>(buffer_limit_/256,32);
        if(!command_capacity) throw GpuUnavailable("GPU device buffer cannot hold one command");
        if(reserve(uniforms_,uniform_capacity_,std::max<std::size_t>(256,std::min<std::size_t>(uniforms.size()*4,command_capacity*256)),wgpu::BufferUsage::Uniform|wgpu::BufferUsage::CopyDst)) previous_uniforms_.clear();
        const auto constant_upload=state.pool.upload([&](std::size_t offset,const Complex* values,std::size_t bytes){queue_.writeBuffer(*constants_,offset,values,bytes);});
        stats.upload_bytes+=constant_upload;stats.sliced_constant_upload_bytes+=constant_upload;
        auto upload=[&](std::vector<std::uint32_t>& previous,const std::vector<std::uint32_t>& data,wgpu::Buffer target) {
            if(previous.size()!=data.size()) {queue_.writeBuffer(target,0,data.data(),data.size()*4);stats.upload_bytes+=data.size()*4;}
            else for(std::size_t i=0;i<data.size();) {
                if(previous[i]==data[i]) {++i;continue;}
                const auto begin=i;auto end=++i;
                while(i<data.size() && i-end<32) {if(previous[i]!=data[i]) end=i+1;++i;}
                queue_.writeBuffer(target,begin*4,data.data()+begin,(end-begin)*4);stats.upload_bytes+=(end-begin)*4;
            }
            previous=data;
        };
        upload(previous_meta_,meta,*meta_);
        if(optimization::PreparedGpuBindings::refresh(graph.optimizations,generation_,binding_generation_,[&] {
            bindings_.clear();
            for(std::size_t bank=0;bank<arenas_.size();++bank) {
                const std::array<wgpu::Buffer,7> buffers{*arenas_[bank],*constants_,*meta_,*uniforms_,*result_,*cache_,*outer_};
                const std::array<std::size_t,7> sizes{arena_capacities_[bank],constants_capacity_,meta_capacity_,32,result_capacity_,std::max<std::size_t>(16,cache_capacity_),outer_capacity_};
                bindings_.emplace_back(optimization::make_gpu_bindings(device_,*layout_,buffers,sizes));check_();
            }
        })) ++stats.sliced_bind_group_builds;

        const wgpu::ComputePipeline pipelines[]{*small_,*large_,*finish_,*outer_step_,*outer_finish_};
        // A command window has no effect on the amount of work accepted by a query.
        for(std::size_t first=0;first<std::max<std::size_t>(1,dispatches.size());first+=command_capacity) {
            const auto end=std::min<std::size_t>(dispatches.size(),first+command_capacity);
            const std::vector<std::uint32_t> window(uniforms.begin()+first*64,uniforms.begin()+end*64);
            if(!window.empty()) upload(previous_uniforms_,window,*uniforms_);
            wgpu::CommandEncoderDescriptor ed=wgpu::Default;wgpu::raii::CommandEncoder encoder=device_.createCommandEncoder(ed);
            const bool separate_passes=std::getenv("CARRIER_GPU_SEPARATE_PASSES") && std::string_view(std::getenv("CARRIER_GPU_SEPARATE_PASSES"))=="1";
            wgpu::ComputePassDescriptor pd=wgpu::Default;wgpu::raii::ComputePassEncoder pass;if(!separate_passes)pass=encoder->beginComputePass(pd);
            for(std::size_t i=first;i<end;++i) {
                if(separate_passes)pass=encoder->beginComputePass(pd);
                const auto& dispatch=dispatches[i];const auto dynamic=std::uint32_t((i-first)*256);
                pass->setPipeline(pipelines[dispatch.pipeline]);pass->setBindGroup(0,*bindings_[dispatch.bank],1,&dynamic);pass->dispatchWorkgroups(dispatch.x,dispatch.y,dispatch.z);if(separate_passes)pass->end();
            }
            if(!separate_passes)pass->end();
            const bool last=final && end==dispatches.size();
            if(last) encoder->copyBufferToBuffer(*result_,0,*slot.buffer,0,result_bytes);
            wgpu::CommandBufferDescriptor cd=wgpu::Default;wgpu::raii::CommandBuffer command_buffer=encoder->finish(cd);auto raw=*command_buffer;queue_.submit(1,&raw);++submitted_;check_();
            if(!final && cpu_workers && !cpu_task.valid()) {
                cpu_task=std::async(std::launch::async,[&] {
                    return HybridConditioning::run(graph,dependencies,needed,lane_at,work,cpu_workers);
                });
            }
            // Bound pending upload staging memory too, rather than accumulating all
            // waves in the driver. The final readback remains asynchronous.
            if(inflight.submitted(meta.size()*4+(end-first)*256,last,stats,[&]{
                ProgressScope wait("gpu.sliced.queue_wait",0,first_queue_wait);
                wait_complete();first_queue_wait=false;
                completed_lanes=final?gpu_lanes:(end==dispatches.size()?gpu_lanes:gpu_lanes-active);
            })) {
                const auto now=std::chrono::steady_clock::now();
                work.gpu_timing(wave_lanes,std::chrono::duration<double>(now-wave_started).count());
                wave_started=now;wave_lanes=0;
            }
        }
        dispatch_count+=dispatches.size();
        if(!final && end_ordinal<total && batch_tuner.probing()) {
            // Calibrate only a few complete batches. Steady-state execution
            // keeps the existing bounded asynchronous submission window.
            wait_complete();completed_lanes=gpu_lanes;
            const auto previous=batch_tuner.batch();
            if(batch_tuner.observe(active,std::chrono::duration<double>(std::chrono::steady_clock::now()-batch_started).count())) {
                ProgressScope::note("gpu.sliced.batch_tuning",[&](auto& log){
                    log<<" previous_lanes="<<previous<<" next_lanes="<<batch_tuner.batch()
                       <<" capacity_lanes="<<batch<<" probing="<<batch_tuner.probing()
                       <<" best_lanes_per_s="<<batch_tuner.best_rate();
                });
            }
        }
        // Submitted work is not completed GPU work. Report the first wave,
        // then work-count milestones, without a timer or additional fences.
        if(!final && (end_ordinal>=next_report || end_ordinal==total)) {
            ProgressScope::note("gpu.sliced.submitted",[&](auto& log) {
                const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-execution_started).count();
                const auto completed=std::min<std::size_t>(total,completed_lanes+cpu.lanes);
                log<<" batches="<<batches<<" submitted_lanes="<<gpu_lanes<<" effective_lanes="<<total
                   <<" completed_gpu_lanes="<<completed_lanes<<" next_batch_lanes="<<batch_tuner.batch()
                   <<" resident_arena_bytes="<<std::accumulate(arena_capacities_.begin(),arena_capacities_.end(),std::uint64_t(0))<<" dispatches="<<dispatch_count
                   <<" elapsed_s="<<elapsed<<" progress="<<completed<<'/'<<total;
                progress_detail::write_eta(log,elapsed,completed,total-completed);
            });
            next_report=end_ordinal+std::max<std::size_t>(1,total/100);
        }
        if(final) break;
    }
    const auto result_bytes=std::size_t(graph.key_count)*16;
    auto mapping=std::make_shared<Mapping>();wgpu::BufferMapCallbackInfo cb=wgpu::Default;
    cb.mode=wgpu::CallbackMode::AllowSpontaneous;cb.userdata1=new std::shared_ptr<Mapping>(mapping);
    cb.callback=[](WGPUMapAsyncStatus status,WGPUStringView,void* data,void*) {
        std::unique_ptr<std::shared_ptr<Mapping>> p(static_cast<std::shared_ptr<Mapping>*>(data));
        (**p).status=status;(**p).done.store(true,std::memory_order_release);
    };
    slot.mapping=mapping;slot.submission=submitted_;
    slot.buffer->mapAsync(wgpu::MapMode::Read,0,result_bytes,cb);
    state.signature=std::move(signature);state.filled=std::move(filled);state.tags=std::move(tags);state.previous_rows=std::move(rows);state.patterns=std::move(patterns);
    stats.sliced_cache_hits+=cache_hits;stats.sliced_cache_cells+=reused_cells;
    stats.dispatches+=dispatch_count;stats.jobs+=std::uint64_t(gpu_lanes)*graph.steps.size();stats.download_bytes+=result_bytes;
    stats.sliced_arena_bytes=std::accumulate(arena_capacities_.begin(),arena_capacities_.end(),std::uint64_t(0));stats.sliced_retained_bytes=cache_bytes;stats.sliced_executed_lanes+=gpu_lanes;
    if(cpu.lanes) {++stats.hybrid_queries;stats.hybrid_cpu_lanes+=cpu.lanes;stats.hybrid_gpu_lanes+=gpu_lanes;}
    stats.hybrid_cpu_workers=cpu.workers;stats.hybrid_cpu_tensor_tasks+=cpu.tensor_tasks;
    stats.sliced_memo_nodes+=std::count(modes.begin(),modes.end(),2u);stats.sliced_outer_queries+=use_outer;
    ++stats.sliced_queries;stats.sliced_assignments+=assignments;stats.sliced_batches+=batches;
    ++stats.sliced_key_batches;stats.sliced_keys+=graph.key_count;stats.sliced_skipped_dispatches+=skipped;
    for(std::size_t node=0;node<nodes;++node) if(uniform[node]) stats.sliced_uniform_cells+=sizes[node];
}
}
