#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <span>
#include <array>
namespace carrier {
enum class PhaseTrialStage { direct, front, middle };
enum class PhaseRejection { none, disabled, empty, unsupported_start, too_few_terms,
    support_limit, magnitude_overflow, address_width, cost, workspace, count };
inline constexpr std::array<const char*,static_cast<std::size_t>(PhaseRejection::count)> phase_rejection_names{
    "accepted", "disabled", "empty", "unsupported_start", "too_few_terms",
    "support_limit", "magnitude_overflow", "address_width", "cost", "workspace"};
struct PhaseTrialStatistics {
    std::array<std::size_t,static_cast<std::size_t>(PhaseRejection::count)> outcomes{};
    std::size_t errors=0;
};
struct PhaseLoweringResult {
    std::size_t consumed;
    CarrierSlice slice;
};
class PhaseSliceLowering final : public optimization::StageAction<optimization::Semantic::deferred, optimization::Engine::contraction> {
public:
    static void record(PhaseTrialStage, PhaseRejection);
    static PhaseTrialStatistics statistics(PhaseTrialStage);
    static std::optional<PhaseLoweringResult> apply(std::span<const QuantumOperation>,
        const Integer& qubits, optimization::Policy = {}, std::size_t* scanned = nullptr, Integer first_operation = 0, PhaseTrialStage = PhaseTrialStage::direct);
};
}
