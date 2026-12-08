#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <webgpu/webgpu.hpp>
#include <webgpu/webgpu-raii.hpp>
#include <functional>
#include "carrier/common/execution/gpu_memory_budget.hpp"
#include <memory>
#include <array>
#include <atomic>
#include "contraction/deferred/back/webgpu/hybrid_conditioning.hpp"
namespace carrier::webgpu_detail {
// A sliced execution lease protects resources; service lock may be released in waits.
class ConditionedExecutor final {
public:
    ConditionedExecutor(wgpu::Device,wgpu::Queue,std::function<void()> check,std::string_view adapter={});
    ~ConditionedExecutor();
    // Scoped hooks never outlive the caller's service lock. The sliced lease
    // remains held while hooks temporarily release that lock.
    class ScopedWaits {
        ConditionedExecutor& owner_;
    public:
        ScopedWaits(ConditionedExecutor& owner,std::function<void()> submitted,
                    std::function<void(std::function<bool()>)> ready):owner_(owner) {
            owner_.wait_submitted_=std::move(submitted);owner_.wait_ready_=std::move(ready);
        }
        ScopedWaits(const ScopedWaits&)=delete;
        ScopedWaits& operator=(const ScopedWaits&)=delete;
        ~ScopedWaits(){owner_.wait_submitted_={};owner_.wait_ready_={};}
    };
    static void prepare(const ConditionedComputeGraph&);
    std::vector<Complex> execute_many(const ConditionedComputeGraph&,ComputeStatistics&,bool hybrid=false);
    std::vector<std::vector<Complex>> execute_pipeline(std::span<const ConditionedComputeGraph>,ComputeStatistics&,bool hybrid=false);
    Complex execute(const ConditionedComputeGraph&,ComputeStatistics&,std::int64_t* binary_exponent=nullptr,bool hybrid=false);
private:
    std::vector<std::vector<Complex>> execute_prepared_pipeline(std::span<const ConditionedComputeGraph>,ComputeStatistics&,bool hybrid);
    struct Mapping {std::atomic<bool> done=false;WGPUMapAsyncStatus status=WGPUMapAsyncStatus_Error;};
    struct Readback {
        wgpu::raii::Buffer buffer;
        std::size_t capacity=0,bytes=0;
        std::uint64_t submission=0;
        std::shared_ptr<Mapping> mapping;
        std::vector<ConditioningValue> cpu_sums;
        optimization::Policy optimizations;
    };
    std::array<Readback,2> readbacks_;
    void submit(const ConditionedComputeGraph&,ComputeStatistics&,std::size_t,bool hybrid);
    std::vector<Complex> collect(std::size_t,std::int64_t* binary_exponent=nullptr);
    void drain() noexcept;
    void wait_complete();
    std::uint64_t submitted_=0,completed_=0;
    std::function<void()> wait_submitted_;
    std::function<void(std::function<bool()>)> wait_ready_;
    struct State;
    std::unique_ptr<State> state_;
    wgpu::Device device_;
    wgpu::Queue queue_;
    std::function<void()> check_;
    wgpu::raii::ComputePipeline large_,small_,finish_,outer_step_,outer_finish_;
    wgpu::raii::BindGroupLayout layout_;
    std::vector<wgpu::raii::BindGroup> bindings_;
    std::vector<wgpu::raii::Buffer> arenas_;
    std::vector<std::size_t> arena_capacities_;
    GpuMemoryBudget memory_budget_;
    wgpu::raii::Buffer cache_,constants_,meta_,uniforms_,outer_,result_;
    std::size_t result_capacity_=0,cache_capacity_=0,constants_capacity_=0,meta_capacity_=0,uniform_capacity_=0,outer_capacity_=0;
    std::uint64_t binding_limit_=0,buffer_limit_=0,generation_=0,binding_generation_=~0ULL;
    std::vector<std::uint32_t> previous_meta_,previous_uniforms_;
    wgpu::raii::Buffer buffer(std::size_t,wgpu::BufferUsage);
    bool reserve(wgpu::raii::Buffer&,std::size_t&,std::size_t,wgpu::BufferUsage);
};
}
