#include "contraction/deferred/back/binary-scale/strategy.hpp"
#include "contraction/deferred/back/webgpu/hybrid_conditioning.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include "carrier/contraction/deferred/back/float_contraction_kernel.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <chrono>

namespace carrier::webgpu_detail {
std::pair<std::size_t, std::size_t> ConditioningWorkQueue::take(std::size_t count) {
    auto begin = next_.load(std::memory_order_relaxed);
    while (begin < end_) {
        const auto end = begin + std::min(count, end_ - begin);
        if (next_.compare_exchange_weak(begin, end, std::memory_order_relaxed))
            return {begin, end};
    }
    return {end_, end_};
}
std::pair<std::size_t,std::size_t> ConditioningWorkQueue::take_cpu(bool first) {
    return schedule_.take(next_,end_,first);
}
ConditioningValue ConditioningValue::normalized(ConditioningValue x) {
    return optimization::SeparatedFractionalScale::normalize(x);
}
ConditioningValue ConditioningValue::multiply(ConditioningValue a, ConditioningValue b) {
    return optimization::SeparatedFractionalScale::multiply(a,b);
}
ConditioningValue ConditioningValue::add(ConditioningValue a, ConditioningValue b) {
    return optimization::SeparatedFractionalScale::add(a,b);
}
std::size_t HybridConditioning::workers(const ConditionedComputeGraph &graph, std::size_t lanes) {
    const auto threads = Parallel::concurrency();
    if (threads < 2 || !lanes)
        return 0;
    std::size_t bytes = graph.key_count * sizeof(ConditioningValue);
    for (const auto &input : graph.inputs)
        bytes += std::size_t(input.size) * (sizeof(Complex) + sizeof(ConditioningValue)) + 128;
    for (const auto &step : graph.steps)
        bytes += std::size_t(step.size) * (sizeof(Complex) + sizeof(ConditioningValue)) + 128;
    // Avoid giving every remaining lane to a different CPU worker before the
    // GPU can claim its next batch. Large queues still use every spare thread.
    const auto useful = (lanes + threads - 1) / threads;
    return std::min({threads - 1, useful, WorkspaceBudget::automatic(graph.optimizations) / std::max<std::size_t>(1, bytes)});
}
CpuConditioningResult HybridConditioning::run(const ConditionedComputeGraph &graph,
                                 const std::vector<std::uint32_t> &dependencies,
                                 const std::vector<std::vector<unsigned char>> &needed,
                                 const std::function<ConditioningLane(std::size_t)> &lane_at, ConditioningWorkQueue &queue,
                                 std::size_t workers) {
    const optimization::FractionalScaleStrategy scaling(graph.optimizations);
    const optimization::BinaryScaleStrategy tensor_scaling(graph.optimizations);
    std::vector<CpuConditioningResult> partial(workers);
    const auto project = [](const ConditionedProjection &p, std::size_t key) {
        return p.low[key & 2047] | p.high[key >> 11];
    };
    struct ProjectionView {
        const ConditionedProjection *p;
        std::size_t offset = 0;
        std::size_t at(std::size_t key) const {
            key |= offset;
            return p->low[key & 2047] | p->high[key >> 11];
        }
    };
    std::vector<std::vector<ProjectionView>> projections(graph.steps.size());
    for (std::size_t i = 0; i < graph.steps.size(); ++i)
        for (const auto &input : graph.steps[i].inputs)
            projections[i].push_back({&input.projection});
    try {
        Parallel::for_each_cooperative(workers, 1, [&](std::size_t index) {
            auto &result = partial[index];
            result.sums.resize(graph.key_count);
            std::vector<std::vector<Complex>> values(dependencies.size());
            std::vector<std::int64_t> exponents(dependencies.size());
            std::vector<std::vector<ConditioningValue>> scaled(dependencies.size());
            std::vector<int> minimum(dependencies.size()), maximum(dependencies.size());
            auto read = [&](std::size_t node, std::size_t key) {
                return scaled[node].empty() ? scaling.normalize(ConditioningValue{values[node][key], exponents[node]})
                                            : scaled[node][key];
            };
            std::vector<FloatTensorClass> classes(dependencies.size());
            std::vector<std::uint64_t> tags(dependencies.size(), ~0ULL);
            for (;;) {
                // One lane at a time bounds the tail when the GPU finishes first.
                const auto [begin, end] = queue.take_cpu(result.lanes==0);
                if (begin == end)
                    break;
                struct CpuTimer {
                    ConditioningWorkQueue& queue;std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
                    ~CpuTimer(){queue.cpu_timing(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());}
                } timer{queue};
                const auto lane = lane_at(begin);
                const auto *live = needed.empty() ? nullptr : &needed[lane.root];
                for (std::size_t node = 0; node < values.size(); ++node) {
                    if (live && !(*live)[node])
                        continue;
                    const auto tag = (std::uint64_t(lane.key) << 32) | (lane.assignment & dependencies[node]);
                    if (tags[node] == tag)
                        continue;
                    Real largest = 0;
                    classes[node] = {};
                    if (node < graph.inputs.size()) {
                        const auto &input = graph.inputs[node];
                        values[node].resize(input.size);
                        std::uint32_t fixed = 0;
                        for (auto [cut, bit] : input.cuts)
                            if ((lane.assignment >> cut) & 1)
                                fixed |= 1u << bit;
                        const auto row =
                            graph.constant_rows.empty()
                                ? std::size_t(lane.key) * (graph.constants.size() / graph.key_count) +
                                      input.constant
                                : graph.constant_rows[std::size_t(lane.key) * graph.inputs.size() + node];
                        exponents[node] = 0;
                        for (std::size_t k = 0; k < input.size; ++k) {
                            const auto value = graph.constants[row + (fixed | project(input.projection, k))];
                            values[node][k] = value;
                            classes[node].observe(value);
                            largest = std::max({largest, std::abs(value.real), std::abs(value.imag)});
                        }
                    } else {
                        const auto &step = graph.steps[node - graph.inputs.size()];
                        values[node].resize(step.size);
                        const auto arity = step.inputs.size();
                        std::int64_t low_exponent = 0, high_exponent = 0;
                        bool per_cell = false;
                        for (const auto &input : step.inputs) {
                            per_cell = per_cell || !scaled[input.node].empty();
                            low_exponent += minimum[input.node];
                            high_exponent += maximum[input.node] + 1;
                        }
                        // Preserve tiny products which later large factors can
                        // restore. Most circuit tensors use the vectorized kernel.
                        per_cell = per_cell || low_exponent < -120 || high_exponent > 120;
                        if (per_cell) {
                            scaled[node].resize(step.size);
                            const auto axis = std::size_t(1) << step.axis, mask = axis - 1;
                            for (std::size_t k = 0; k < step.size; ++k) {
                                const auto low = (k & mask) | ((k & ~mask) << 1), high = low | axis;
                                ConditioningValue a=scaling.one<ConditioningValue>(), b=a;
                                for (const auto &input : step.inputs) {
                                    a = scaling.multiply(
                                        a, read(input.node, project(input.projection, low)));
                                    b = scaling.multiply(
                                        b, read(input.node, project(input.projection, high)));
                                }
                                scaled[node][k] = scaling.add(a, b);
                            }
                            tags[node] = tag;
                            continue;
                        }
                        scaled[node].clear();
                        std::array<const Complex *, 32> stack_inputs;
                        std::array<FloatTensorClass, 32> stack_classes;
                        std::vector<const Complex *> heap_inputs;
                        std::vector<FloatTensorClass> heap_classes;
                        if (arity > stack_inputs.size()) {
                            heap_inputs.resize(arity);
                            heap_classes.resize(arity);
                        }
                        auto inputs = std::span<const Complex *>(
                            arity <= stack_inputs.size() ? stack_inputs.data() : heap_inputs.data(), arity);
                        auto kinds = std::span<FloatTensorClass>(
                            arity <= stack_classes.size() ? stack_classes.data() : heap_classes.data(),
                            arity);
                        exponents[node] = 0;
                        for (std::size_t i = 0; i < arity; ++i) {
                            const auto source = step.inputs[i].node;
                            inputs[i] = values[source].data();
                            kinds[i] = classes[source];
                            exponents[node] += exponents[source];
                        }
                        const auto parallelism =
                            std::max<std::size_t>(1, (Parallel::concurrency() - 1) / workers);
                        const auto tiles = std::bit_floor(
                            std::max<std::size_t>(1, std::min<std::size_t>(parallelism, step.size / 32768)));
                        if (tiles == 1) {
                            classes[node] = FloatContractionKernel::execute(
                                inputs, kinds, projections[node - graph.inputs.size()],
                                std::size_t(1) << step.axis, std::span<Complex>(values[node]), largest,graph.optimizations);
                        } else {
                            const auto tile_size = step.size / tiles, axis = std::size_t(1) << step.axis,
                                       mask = axis - 1;
                            std::vector<FloatTensorClass> tile_classes(tiles);
                            std::vector<Real> maxima(tiles);
                            Parallel::for_each_cooperative(tiles, 1, [&](std::size_t tile) {
                                const auto begin = tile * tile_size;
                                auto shifted = projections[node - graph.inputs.size()];
                                for (auto &projection : shifted)
                                    projection.offset = (begin & mask) | ((begin & ~mask) << 1);
                                tile_classes[tile] = FloatContractionKernel::execute(
                                    inputs, kinds, shifted, axis,
                                    std::span<Complex>(values[node]).subspan(begin, tile_size), maxima[tile],graph.optimizations);
                            },graph.optimizations);
                            result.tensor_tasks += tiles;
                            for (std::size_t tile = 0; tile < tiles; ++tile) {
                                classes[node].real = classes[node].real && tile_classes[tile].real;
                                classes[node].unit = classes[node].unit && tile_classes[tile].unit;
                                largest = std::max(largest, maxima[tile]);
                            }
                        }
                    }
                    if (!std::isfinite(largest))
                        throw std::overflow_error("CPU hybrid tensor overflow");
                    if (tensor_scaling.tensor(values[node],largest,exponents[node]))
                        classes[node].unit = false;
                    Real smallest = std::numeric_limits<Real>::infinity(), greatest = 0;
                    for (const auto value : values[node]) {
                        const auto magnitude = std::max(std::abs(value.real), std::abs(value.imag));
                        if (magnitude > 0)
                            smallest = std::min(smallest, magnitude);
                        greatest = std::max(greatest, magnitude);
                    }
                    minimum[node] = std::isfinite(smallest) ? std::ilogb(smallest) : 0;
                    maximum[node] = greatest > 0 ? std::ilogb(greatest) : 0;
                    tags[node] = tag;
                }
                if (live) {
                    const auto root = graph.roots[lane.root];
                    result.rows.push_back({begin, read(root, 0)});
                } else {
                    ConditioningValue product=scaling.one<ConditioningValue>();
                    for (auto root : graph.roots)
                        product = scaling.multiply(product, read(root, 0));
                    result.sums[lane.key] = scaling.add(result.sums[lane.key], product);
                }
                ++result.lanes;
            }
            result.workers = result.lanes ? 1 : 0;
        },graph.optimizations);
    } catch (...) {
        queue.cancel();
        throw;
    }
    CpuConditioningResult result;
    result.sums.resize(graph.key_count);
    for (auto &part : partial) {
        result.lanes += part.lanes;
        result.workers += part.workers;
        result.tensor_tasks += part.tensor_tasks;
        for (std::size_t key = 0; key < graph.key_count; ++key)
            result.sums[key] = scaling.add(result.sums[key], part.sums[key]);
        result.rows.insert(result.rows.end(), part.rows.begin(), part.rows.end());
    }
    return result;
}
} // namespace carrier::webgpu_detail
