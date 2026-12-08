#pragma once
#include <tuple>
#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
#include <limits>
namespace carrier {
// One immutable Carrier/session per scheduled layer. Neighboring boundary messages
// may share contraction work; source Carrier identities are preserved.
class LayerPlan final {
  public:
    using Stats = LayerReport;
    static constexpr std::size_t unlimited_scope = std::numeric_limits<std::size_t>::max();
    explicit LayerPlan(FactorGraph graph, std::size_t scope = unlimited_scope, bool defer_merges = false, optimization::Policy optimizations = {});
    const FactorGraph &graph() const { return graph_; }
    static std::tuple<std::size_t, Integer, Integer> score(const FactorGraph &graph,optimization::Policy optimizations = {});
    const Stats &statistics() const { return stats_; }
    std::size_t cached_carriers() const { return sessions_.size(); }
    FactorNetworkResult cached_message(std::size_t index) const { return sessions_.at(index)->compile(); }

  private:
    FactorGraph graph_;
    Stats stats_;
    std::vector<std::shared_ptr<FactorNetworkSession>> sessions_;
};
} // namespace carrier
