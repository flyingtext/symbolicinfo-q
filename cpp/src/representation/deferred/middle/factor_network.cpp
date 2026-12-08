#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/representation/deferred/middle/factor_network.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
namespace carrier {
FactorNetwork::FactorNetwork(std::vector<AdaptiveFactor> factors, std::set<Integer> boundary, optimization::Policy optimizations)
    : boundary_(std::move(boundary)), optimizations_(std::move(optimizations)) {
    for(auto& factor:factors) factor=factor.with_optimizations(optimizations_);
    factors_=std::make_shared<const std::vector<AdaptiveFactor>>(std::move(factors));
    for (const auto &v : boundary_)
        if (v < 0)
            throw std::invalid_argument("negative boundary variable");
}
FactorNetworkSession FactorNetwork::session(FactorNetworkOptions options, RepresentationPolicy policy) const {
    return FactorNetworkSession(*this, options, policy);
}
std::vector<AdaptiveFactor> FactorNetworkResult::materialized() const {
    auto result = factors;
    for(auto& factor:result) factor=factor.with_optimizations(optimizations);
    const RepresentationPolicy policy{.optimizations=optimizations};
    if (exponent) {
        if (exponent > std::numeric_limits<int>::max() ||
            exponent < -std::int64_t(std::numeric_limits<int>::max()))
            throw std::overflow_error("boundary scale out of range");
        // Scale each terminal once, after summing the children.
        AdaptiveFactor product(Factor{{}, {{0, 1}}},optimizations);
        for (const auto &factor : result)
            product = product.multiplied(factor,policy);
        if (product.variables().empty())
            return {AdaptiveFactor(Factor{{}, {{0, amplitude()}}},optimizations)};
        auto remaining = exponent;
        while (remaining && !product.zero()) {
            const auto step = static_cast<int>(std::clamp(remaining, std::int64_t(-60), std::int64_t(60)));
            product = product.multiplied(
                AdaptiveFactor(Factor{{}, {{0, BinaryScale::apply(Number(Real(1)), -step)}}},optimizations),policy);
            remaining -= step;
        }
        result = {std::move(product)};
    }
    return result;
}
Number FactorNetworkResult::amplitude() const {
    const optimization::NumberProduct product(optimizations);
    Number value = 1;
    for (const auto &factor : factors) {
        if (!factor.variables().empty())
            throw std::logic_error("boundary variables are not yet contracted");
        value = product(value, factor.at(0));
    }
    if (!exponent || value.is_zero())
        return value;
    if (exponent > std::numeric_limits<int>::max() ||
        exponent < -std::int64_t(std::numeric_limits<int>::max()))
        throw std::overflow_error("boundary scale out of range");
    return BinaryScale::apply(value, -int(exponent));
}
} // namespace carrier
