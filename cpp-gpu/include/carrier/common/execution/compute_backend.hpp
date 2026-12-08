#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <cstdint>
#include <memory>
#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <stdexcept>
#include <vector>
namespace carrier {
class GpuUnavailable : public std::runtime_error {
public: using std::runtime_error::runtime_error;
};
struct ObservablePrefixResult {virtual ~ObservablePrefixResult()=default;};
enum class ComputeBackend { cpu, gpu, webgpu=gpu, automatic, hybrid };
constexpr bool is_gpu_backend(ComputeBackend value) {
    return value==ComputeBackend::gpu || value==ComputeBackend::hybrid;
}
inline ComputeBackend parse_compute_backend(std::string_view name) {
    if(name=="cpu") return ComputeBackend::cpu;
    if(name=="gpu" || name=="webgpu") return ComputeBackend::gpu;
    if(name=="hybrid") return ComputeBackend::hybrid;
    if(name=="auto") return ComputeBackend::automatic;
    throw std::invalid_argument("backend must be cpu, gpu, hybrid or auto");
}
// GPU-local array addresses only. Simulation keys remain arbitrary precision.
struct DenseComputeJob {
    std::uint32_t dimension=0, eliminated_axis=0;
    std::vector<Complex> values;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> projections; // input-major, dimension entries per input
};
struct DenseGraphStep {
    std::uint32_t dimension=0, eliminated_axis=0, output=0;
    std::vector<std::uint32_t> offsets, projections;
};
struct DenseComputeGraph {
    std::vector<Complex> constants;
    std::uint32_t cells=0;
    std::vector<DenseGraphStep> steps;
    std::vector<std::pair<std::uint32_t,std::uint32_t>> roots;
    optimization::Policy optimizations;
};
// Compact split address tables; no 2^width table per operand.
struct ConditionedProjection {std::vector<std::uint32_t> low, high;bool operator==(const ConditionedProjection&) const=default;};
struct ConditionedOperand {std::uint32_t node=0;ConditionedProjection projection;bool operator==(const ConditionedOperand&) const=default;};
struct ConditionedInput {
    std::uint32_t output=0, size=0, constant=0, constant_size=0;
    ConditionedProjection projection;
    std::vector<std::pair<std::uint32_t,std::uint32_t>> cuts;
    bool operator==(const ConditionedInput&) const=default;
};
struct ConditionedStep {
    std::uint32_t output=0, size=0, axis=0;
    std::vector<ConditionedOperand> inputs;
    bool operator==(const ConditionedStep&) const=default;
};
// Second contraction over the cut-dependency tables of the inner scalar roots.
struct ConditionedOuterPlan {
    std::uint32_t cells=0;
    std::vector<std::uint32_t> inputs,offsets,sizes;
    std::vector<ConditionedStep> steps;
    std::vector<std::uint32_t> roots;
    bool operator==(const ConditionedOuterPlan&) const=default;
};
struct ConditionedComputeGraph {
    std::uint32_t cells=0, cut_count=0, key_count=1;
    // Optional key-major input row offsets into a deduplicated constant pool.
    std::vector<std::uint32_t> constant_rows;
    std::optional<ConditionedOuterPlan> outer;
    std::vector<Complex> constants;
    std::vector<ConditionedInput> inputs;
    std::vector<ConditionedStep> steps;
    std::vector<std::uint32_t> roots;
    optimization::Policy optimizations;
};
// Sparse Walsh coefficients of (phase angle, log modulus), followed by local
// mixers. Coefficients stay sparse on the host.
struct PhaseComputeLayer {
    std::vector<std::pair<std::uint32_t,Complex>> spectrum;
    std::vector<std::array<Complex,4>> output;
    bool operator==(const PhaseComputeLayer&) const=default;
};
// Immutable compiler output. Header: physical qubits, steps, maximum live cells.
// Eight words per step: qubit, axis, input count/offset, phase count/mask/rotation
// offsets, and local output matrix offset. Masks address local frontier cells.
struct FrontierComputePlan {
    const std::vector<std::uint32_t> metadata;
    const std::vector<Complex> coefficients;
    const std::uint64_t work;
    const optimization::Policy optimizations;
    FrontierComputePlan(std::vector<std::uint32_t>,std::vector<Complex>,std::uint64_t,optimization::Policy);
};
struct ComputeStatistics {
    std::uint64_t frontier_buffer_builds=0,frontier_buffer_hits=0,frontier_idle_bytes=0;
    std::uint64_t frontier_batches=0,frontier_shots=0,frontier_plan_builds=0,frontier_plan_hits=0;
    std::uint64_t sliced_bind_group_builds=0;
    std::uint64_t sliced_submission_waits=0;
    std::uint64_t dispatches=0, jobs=0, upload_bytes=0, download_bytes=0;
    std::uint64_t sliced_queries=0, sliced_assignments=0, sliced_batches=0;
    std::uint64_t sliced_cache_hits=0,sliced_cache_cells=0;
    std::uint64_t conditional_batches=0,conditional_pairs=0;
    std::uint64_t sliced_key_batches=0,sliced_keys=0,sliced_skipped_dispatches=0,sliced_uniform_cells=0;
    std::uint64_t sliced_plan_builds=0,sliced_plan_hits=0,sliced_constant_upload_bytes=0;
    // Arena/retained bytes describe the last query; other counters accumulate.
    std::uint64_t sliced_arena_bytes=0,sliced_retained_bytes=0,sliced_memo_nodes=0,sliced_outer_queries=0,sliced_executed_lanes=0;
    std::uint64_t sliced_pending_peak=0;
    std::uint64_t hybrid_queries=0,hybrid_cpu_lanes=0,hybrid_gpu_lanes=0,hybrid_cpu_workers=0,hybrid_cpu_tensor_tasks=0;
    // Explicit phase submission waits; readback completion is counted separately by neither this field nor dispatches.
    std::uint64_t phase_submission_waits=0;
    std::uint64_t phase_readback_allocations=0;
    std::uint64_t phase_spectrum_allocations=0;
    std::uint64_t phase_transfer_waits=0;
    std::uint64_t phase_layer_copies=0;
    std::uint64_t phase_workspace_allocations=0,phase_pair_table_hits=0,phase_specializations=0;
    std::uint64_t phase_gather_allocations=0,phase_stream_blocks=0,phase_stream_allocations=0,phase_stream_bytes=0;
    std::string adapter;
};
// Process-wide service; concurrent calls serialize queue/buffer use. Configuration
// is synchronized as well. A null result asks the caller to use its exact CPU path.
class ComputeExecutor final {
public:
    static void select(ComputeBackend);
    static ComputeBackend selected();
    static ComputeBackend selected(const optimization::Policy&);
    static std::string initialize();
    static std::optional<std::vector<std::uint32_t>> sample_frontier(
        std::shared_ptr<const FrontierComputePlan>,std::span<const std::uint32_t> randoms,
        std::uint32_t shots,bool indexed);
    static std::optional<std::vector<std::vector<Complex>>> dense(std::span<const DenseComputeJob>,optimization::Policy policy={});
    static std::optional<std::vector<Real>> observable_prefix(std::span<const Real> z, std::span<const Real> readout);
    // Flattened equal-width circuits. Submit keeps output on device until collect.
    // Independent tickets may be submitted before any host collection.
    static std::shared_ptr<ObservablePrefixResult> submit_observable_prefix(std::span<const Real> z,std::span<const Real> readout,unsigned width,bool prepare_readback=false);
    static std::vector<Real> collect_observable_prefix(const std::shared_ptr<ObservablePrefixResult>&);
    static ComputeStatistics statistics();
    static std::size_t storage_binding_limit();
    // Lazy rows: coefficients, two branches per wire, pair multiplicity.
    // Walsh rows: two complex coefficients. Returns certified mass enclosures.
    static std::optional<std::vector<std::array<Real,4>>> conditional_pairs(std::span<const Real>,std::uint32_t width,bool lazy);
    static std::optional<Complex> sliced(const ConditionedComputeGraph&,std::int64_t* binary_exponent=nullptr);
    static std::optional<std::vector<Complex>> sliced_many(const ConditionedComputeGraph&);
    static std::optional<std::vector<std::vector<Complex>>> sliced_pipeline(std::span<const ConditionedComputeGraph>);
    // By default forced branches consume no draw. indexed_draws consumes one
    // position per register bit, for independently indexed external RNG streams.
    // An optional seed generates indexed SplitMix64 on device; random must then
    // be empty. Histogram mode returns [ceil(qubits/32) key words, count] rows;
    // ordinary mode returns one row per shot with a nondeterminism flag instead.
    static std::optional<std::vector<std::uint32_t>> sample_table(std::uint32_t qubits,
        std::span<const std::uint32_t> topology, std::span<const Real> probabilities,
        std::span<const Real> random, std::uint32_t shots, bool indexed_draws=false, std::optional<std::uint64_t> seed={}, bool histogram=false,optimization::Policy policy={},std::span<const std::uint32_t> shot_seeds={});
    // nullopt reads the full state; provided keys preserve order and duplicates.
    // The last content-checked phase state remains resident for repeated queries.
    // input, masks and keys are block-local; streaming reuses one uncached state arena.
    static std::optional<std::vector<Complex>> phase_layers(
        std::span<const std::array<Complex,2>> input, std::span<const PhaseComputeLayer> layers,
        std::optional<std::span<const std::uint32_t>> keys = {}, bool streaming=false,optimization::Policy policy={});
    static std::optional<std::vector<Complex>> phase_batch(std::span<const Real> angles,
        std::span<const std::array<Complex,2>> input, std::span<const std::array<Complex,4>> output);
    static std::optional<std::vector<std::vector<Complex>>> graph(const DenseComputeGraph&);
};
}
