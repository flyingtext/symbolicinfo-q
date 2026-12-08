#pragma once
#include "carrier/common/execution/factor_network_options.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <set>
namespace carrier {
class FactorNetworkSession;
// Immutable conditional-amplitude carrier. Sampling stays with the parent:
// its children are parts of a coherent amplitude network, not independent distributions.
class FactorNetwork final {
  public:
    explicit FactorNetwork(std::vector<AdaptiveFactor> factors, std::set<Integer> boundary = {}, optimization::Policy optimizations = {});
    const std::vector<AdaptiveFactor> &factors() const { return *factors_; }
    const std::set<Integer> &boundary() const { return boundary_; }
    const optimization::Policy& optimizations() const { return optimizations_; }
    FactorNetworkSession session(FactorNetworkOptions options = {}, RepresentationPolicy policy = {}) const;

  private:
    std::shared_ptr<const std::vector<AdaptiveFactor>> factors_;
    std::set<Integer> boundary_;
    optimization::Policy optimizations_;
};
// A boundary tensor product, with an optional binary scale kept until the
// parent's coherent sum. This prevents per-child float32 underflow.
struct FactorNetworkResult {
    std::vector<AdaptiveFactor> factors;
    std::int64_t exponent = 0;
    FactorNetworkReport report;
    optimization::Policy optimizations;
    Number amplitude() const;
    std::vector<AdaptiveFactor> materialized() const;
};
} // namespace carrier
