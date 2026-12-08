#include "contraction/deferred/back/webgpu/conditioned_executor.hpp"
#include <cmath>
#include <cstdlib>
#include "contraction/deferred/back/gpu-demand/batch_tuner.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <iostream>
#include <mutex>
#include <numeric>
using namespace carrier;
static void check(bool value){if(!value)throw std::runtime_error("banked GPU contraction assertion failed");}
int main(){try{
    const bool adaptive=optimization::GpuBatchTuner::adaptive(std::getenv("CARRIER_GPU_BATCH_MODE"));
    wgpu::InstanceDescriptor id=wgpu::Default;wgpu::raii::Instance instance=wgpu::createInstance(id);
    wgpu::RequestAdapterOptions options=wgpu::Default;
    // Software Vulkan is accepted here to exercise WGSL without NVIDIA hardware.
    wgpu::raii::Adapter adapter=instance->requestAdapter(options);
    if(!adapter)return 77;
    std::mutex mutex;std::string error;
    wgpu::DeviceDescriptor descriptor=wgpu::Default;
    descriptor.uncapturedErrorCallbackInfo.userdata1=&error;
    descriptor.uncapturedErrorCallbackInfo.userdata2=&mutex;
    descriptor.uncapturedErrorCallbackInfo.callback=[](WGPUDevice const*,WGPUErrorType,WGPUStringView message,void* data,void* guard){
        std::lock_guard lock(*static_cast<std::mutex*>(guard));*static_cast<std::string*>(data)=std::string(std::string_view(wgpu::StringView(message)));
    };
    wgpu::Limits required=wgpu::Default;required.maxStorageBufferBindingSize=128ULL*1024*1024;descriptor.requiredLimits=&required;
    wgpu::raii::Device device=adapter->requestDevice(descriptor);if(!device)return 77;
    wgpu::raii::Queue queue=device->getQueue();
    auto check_device=[&]{std::lock_guard lock(mutex);if(!error.empty())throw std::runtime_error(error);};
    webgpu_detail::ConditionedExecutor executor(*device,*queue,check_device);
    ConditionedComputeGraph graph;graph.cells=524288;graph.cut_count=6;
    for(unsigned i=0;i<512;++i)graph.constants.push_back({Real(i+1),0});
    graph.constants.push_back({2,0});graph.constants.push_back({3,0});
    ConditionedInput input;input.size=256;input.constant_size=512;input.projection.low.resize(256);
    std::iota(input.projection.low.begin(),input.projection.low.end(),0);input.projection.high={0};input.cuts={{0,8}};
    ConditionedInput scalar;scalar.output=256;scalar.size=1;scalar.constant=512;scalar.constant_size=1;scalar.projection={{0},{0}};
    graph.inputs={input,scalar};ConditionedStep step;step.output=257;step.size=1;step.axis=0;
    step.inputs={{0,{{0,1},{0}}},{1,{{0,0},{0}}}};graph.steps={step};graph.roots={2};
    for(bool memo:{false,true})for(bool fused:{false,true})for(bool banked:{false,true}) {
        graph.optimizations=optimization::Policy{}.with("0094",banked).with("0095",memo).with("0091",fused);
        ComputeStatistics stats;const auto value=executor.execute(graph,stats);
        check(std::abs(value.real-33152)<0.01 && value.imag==0);
        check(stats.sliced_arena_bytes<=512ULL*1024*1024);
        if(!adaptive || !banked)check((stats.sliced_arena_bytes>128ULL*1024*1024)==banked);
    }
    graph.key_count=2;graph.constant_rows={0,512,0,513};graph.optimizations=optimization::Policy{}.with("0095",false);
    ComputeStatistics stats;const auto values=executor.execute_many(graph,stats);
    check(values.size()==2 && std::abs(values[0].real-33152)<0.01 && std::abs(values[1].real-49728)<0.01);
    ConditionedComputeGraph tiny;tiny.cells=524288;tiny.cut_count=6;tiny.constants={{1,0},{2,0}};
    ConditionedInput varying;varying.size=1;varying.constant_size=2;varying.cuts={{0,0}};varying.projection={{0},{0}};
    tiny.inputs={varying};tiny.roots={0};
    for(unsigned repeat=0;repeat<3;++repeat){ComputeStatistics local;check(executor.execute(tiny,local).real==96);}
    ConditionedComputeGraph outer;outer.cells=1048576;outer.cut_count=6;
    outer.constants.resize(20,{1,0});for(unsigned i=16;i<20;++i)outer.constants[i]={2,0};
    ConditionedInput left;left.size=1;left.constant_size=16;left.projection={{0},{0}};
    for(unsigned i=0;i<4;++i)left.cuts.emplace_back(i,i);
    auto right=left;right.output=1;right.constant=16;right.constant_size=4;right.cuts={{4,0},{5,1}};
    outer.inputs={left,right};outer.roots={0,1};outer.outer=ConditionedOuterPlan{};
    auto& plan=*outer.outer;plan.inputs={0,1};plan.offsets={0,16};plan.sizes={16,4};plan.cells=20;
    for(unsigned root=0;root<2;++root){
        auto source=root;auto size=plan.sizes[root];
        while(size>1){
            ConditionedStep reduction;reduction.output=plan.cells;reduction.size=size/2;
            ConditionedProjection projection;projection.low.resize(size);std::iota(projection.low.begin(),projection.low.end(),0);projection.high={0};
            reduction.inputs={{source,projection}};plan.cells+=reduction.size;plan.steps.push_back(reduction);
            source=1+plan.steps.size();size/=2;
        }
        plan.roots.push_back(source);
    }
    for(bool memo:{false,true})for(bool banked:{false,true}){
        outer.optimizations=optimization::Policy{}.with("0094",banked).with("0095",memo);
        ComputeStatistics local;check(executor.execute(outer,local).real==128);
        check(local.sliced_outer_queries==1);check(local.sliced_arena_bytes<=512ULL*1024*1024);
        if(!adaptive || !banked)check((local.sliced_arena_bytes>128ULL*1024*1024)==banked);
    }
    // Compare independently enumerated complex weights with GPU execution of
    // different cut plans, including the total-work ranking used by the CLI.
    std::vector<AdaptiveFactor> factors;std::vector<Factor> reference;
    for(unsigned i=0;i<8;++i){
        Factor factor;factor.variables={Integer(i),Integer((i+1)%8),Integer((i+3)%8)};
        std::sort(factor.variables.begin(),factor.variables.end());
        for(unsigned key=0;key<8;++key)factor.entries.emplace(key,Number(Complex{Real(0.4+0.03*(key+i)),Real(0.01*(int(key)-3))}));
        reference.push_back(factor);factors.emplace_back(factor);
    }
    Number expected=0;
    for(unsigned assignment=0;assignment<256;++assignment){
        Number product=1;
        for(const auto& factor:reference){
            unsigned key=0;for(unsigned bit=0;bit<3;++bit)key|=((assignment>>factor.variables[bit].convert_to<unsigned>())&1)<<bit;
            product=product*factor.entries.at(key);
        }
        expected=expected+product;
    }
    ComputeExecutor::select(ComputeBackend::automatic);
    for(unsigned width:{2,3,4}){
        ConditionedComputeGraph captured;ContractionPlan::FloatSession session;
        check(bool(ContractionPlan::floating_sum(factors,width,1<<20,nullptr,&session,&captured,false)));
        ComputeStatistics local;const auto actual=executor.execute(captured,local);
        const auto target=expected.complex();
        check(std::abs(actual.real-target.real)<0.0001 && std::abs(actual.imag-target.imag)<0.0001);
    }
    check_device();std::cout<<"single/banked arenas, memo, fused kernels and multiple keys agree\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
