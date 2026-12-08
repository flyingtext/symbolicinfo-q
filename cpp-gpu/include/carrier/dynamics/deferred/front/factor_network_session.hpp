#pragma once
#include "carrier/representation/deferred/middle/factor_network.hpp"
#include <mutex>
namespace carrier {
class FactorNetworkSession final {
  public:
    explicit FactorNetworkSession(FactorNetwork source, FactorNetworkOptions options = {}, RepresentationPolicy policy = {});
    FactorNetworkSession &condition(Integer variable, bool value);
    FactorNetworkSession fork() const;
    FactorNetworkResult compile();
    // Partially compile internal axes; remaining axes stay symbolic for the parent.
    FactorNetworkResult compile(std::size_t max_scope);
    FactorNetworkSession &rollback();

  private:
    friend class FactorNetworkCompiler;
    friend class LayerPlan;
    FactorNetworkSession(FactorNetwork, FactorNetworkOptions, RepresentationPolicy, std::map<Integer, bool>);
    FactorNetwork source_;
    FactorNetworkOptions options_;
    RepresentationPolicy policy_;
    std::map<Integer, bool> conditions_;
    std::optional<FactorNetworkResult> compiled_;
    std::map<std::size_t, FactorNetworkResult> partial_;
    mutable std::mutex mutex_;
};
} // namespace carrier
