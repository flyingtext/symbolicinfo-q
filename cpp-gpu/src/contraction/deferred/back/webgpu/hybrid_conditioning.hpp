#pragma once
#include "contraction/deferred/back/hybrid-tail-scheduling/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <atomic>
#include <functional>
#include <utility>

namespace carrier::webgpu_detail {
// A queue owns each ordinal exactly once, independently of device completion order.
class ConditioningWorkQueue final {
  public:
    explicit ConditioningWorkQueue(std::size_t count,optimization::Policy policy={}) : end_(count),schedule_(policy) {}
    std::pair<std::size_t, std::size_t> take(std::size_t count);
    std::pair<std::size_t,std::size_t> take_cpu(bool first);
    void cpu_timing(double seconds) {schedule_.cpu_timing(seconds);}
    void gpu_timing(std::size_t lanes,double seconds) {schedule_.gpu_timing(lanes,seconds);}
    void cancel() { next_.store(end_, std::memory_order_relaxed); }

  private:
    std::atomic<std::size_t> next_{0};
    const std::size_t end_;
    optimization::HybridTailSchedule schedule_;
};
struct ConditioningValue {
    Complex value{};
    std::int64_t exponent = 0;
    static ConditioningValue normalized(ConditioningValue);
    static ConditioningValue add(ConditioningValue, ConditioningValue);
    static ConditioningValue multiply(ConditioningValue, ConditioningValue);
};
struct ConditioningLane {
    std::uint32_t assignment = 0, key = 0, root = 0;
};
struct CpuConditioningResult {
    struct Row {
        std::size_t ordinal;
        ConditioningValue value;
    };
    std::vector<ConditioningValue> sums;
    std::vector<Row> rows;
    std::size_t lanes = 0, workers = 0, tensor_tasks = 0;
};
// CPU tensors and dependency tags are private to each worker. No GPU queue or
// process-wide backend configuration is accessed while the device is executing.
class HybridConditioning final {
  public:
    static std::size_t workers(const ConditionedComputeGraph &, std::size_t lanes);
    static CpuConditioningResult run(const ConditionedComputeGraph &, const std::vector<std::uint32_t> &dependencies,
                              const std::vector<std::vector<unsigned char>> &needed,
                              const std::function<ConditioningLane(std::size_t)> &, ConditioningWorkQueue &,
                              std::size_t workers);
};
} // namespace carrier::webgpu_detail
