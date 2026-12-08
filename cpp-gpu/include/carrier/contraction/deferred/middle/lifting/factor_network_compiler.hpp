#pragma once
#include "carrier/representation/deferred/middle/factor_network.hpp"
#include <functional>
namespace carrier {
class FactorNetworkCompiler final {
  public:
    using Leaf = std::function<FactorNetworkResult(const std::vector<AdaptiveFactor> &, const std::set<Integer> &,
                                             std::size_t)>;
    static bool eligible(const std::vector<AdaptiveFactor> &, FactorNetworkMode);
    static std::optional<FactorNetworkResult> attempt(const std::vector<AdaptiveFactor> &,
                                                const std::set<Integer> &, FactorNetworkOptions, RepresentationPolicy,
                                                Leaf = {});
    static FactorNetworkResult compile(const FactorNetwork &, const std::map<Integer, bool> &, FactorNetworkOptions,
                                 RepresentationPolicy, Leaf = {});

  private:
    static std::optional<FactorNetworkResult> regions(const std::vector<AdaptiveFactor> &,
                                                const std::set<Integer> &, FactorNetworkOptions,
                                                const RepresentationPolicy &, const Leaf &, std::size_t);
    static std::vector<AdaptiveFactor> refine(std::vector<AdaptiveFactor>, const std::set<Integer> &,
                                              const RepresentationPolicy &);
    static bool equivalent(const std::vector<AdaptiveFactor> &, const std::vector<AdaptiveFactor> &);
    static FactorNetworkResult run(std::vector<AdaptiveFactor>, const std::set<Integer> &, FactorNetworkOptions,
                             const RepresentationPolicy &, const Leaf &, std::size_t, bool, bool &);
};
} // namespace carrier
