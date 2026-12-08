#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
namespace carrier::optimization { class ResultMemo; class CostedRepresentation; class ExactDecomposition; class CompressedPartialContraction; }
namespace carrier {
enum class TensorBackend { sparse, walsh, dd };
struct RepresentationPolicy {
    // Optional representation trials, not a restriction on required arithmetic
    // outputs: mixed-basis multiplication can still produce a DD.
    bool walsh = true, dd = true;
    // Trial work only: a required contraction may cost more than this budget.
    std::size_t trial_work = 4096;
    std::size_t minimum_entries = 4;
    optimization::Policy optimizations = {};
    enum class NextOperation { general, point, sum };
    NextOperation next_operation=NextOperation::general;
    bool operator==(const RepresentationPolicy&) const = default;
};
class AdaptiveFactor final {
public:
    explicit AdaptiveFactor(const Factor& source, optimization::Policy policy = {});
    explicit AdaptiveFactor(WalshSpectrum source,optimization::Policy policy = {});
    explicit AdaptiveFactor(DecisionDiagram source);
    AdaptiveFactor(const AdaptiveFactor&);
    AdaptiveFactor& operator=(const AdaptiveFactor&);
    AdaptiveFactor(AdaptiveFactor&&) noexcept = default;
    AdaptiveFactor& operator=(AdaptiveFactor&&) noexcept = default;
    const std::vector<Integer>& variables() const;
    TensorBackend backend() const;
    std::size_t units() const;
    Integer storage_bytes() const;
    bool zero() const;
    // Remove a common positive binary scale; only for conditional ratios.
    AdaptiveFactor rescaled(optimization::Policy policy = {}) const;
    Number at(const Integer& assignment) const;
    AdaptiveFactor with_optimizations(optimization::Policy policy) const;
    Number contract(const Integer& mask,const Integer& pattern,optimization::Policy policy = {}) const;
    AdaptiveFactor conditioned(const Integer& variable,bool value,optimization::Policy policy = {}) const;
    AdaptiveFactor added(const AdaptiveFactor&,optimization::Policy policy={}) const;
    std::vector<AdaptiveFactor> decomposed(const RepresentationPolicy& policy = {}) const;
    AdaptiveFactor optimized(const RepresentationPolicy& policy = {}) const;
    AdaptiveFactor multiplied(const AdaptiveFactor&,const RepresentationPolicy& policy = {}) const;
    AdaptiveFactor summed(const Integer& variable,const RepresentationPolicy& policy = {}) const;
private:
    friend class optimization::CompressedPartialContraction;
    Number contract_impl(const Integer&,const Integer&,const optimization::Policy&) const;
    AdaptiveFactor conditioned_impl(const Integer&,bool,const optimization::Policy&) const;
    AdaptiveFactor summed_impl(const Integer&,const RepresentationPolicy&) const;
    friend class optimization::ExactDecomposition;
    std::vector<AdaptiveFactor> decomposed_impl(const RepresentationPolicy&) const;
    friend class optimization::CostedRepresentation;
    friend class optimization::ResultMemo;
    friend class ContractionPlan;
    friend class FactorNetworkCompiler;
    friend class LayerPlan;
    friend class DenseProgram;
    friend class DenseContraction;
    friend class WebGpuGraphProgram;
    using Storage=std::variant<Factor,WalshSpectrum,DecisionDiagram>;
    optimization::Policy storage_policy_;
    std::shared_ptr<const Storage> value_;
    static std::shared_ptr<const Storage> copy_storage(const std::shared_ptr<const Storage>&,optimization::Policy);
    AdaptiveFactor(std::shared_ptr<const Storage>,optimization::Policy);
    std::optional<int> scale_hint_;
    DecisionDiagram diagram(optimization::Policy policy={}) const;
};
} // namespace carrier
