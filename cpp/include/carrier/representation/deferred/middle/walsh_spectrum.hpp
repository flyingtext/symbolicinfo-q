#pragma once
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <stdexcept>
namespace carrier {
class ConversionLimit : public std::runtime_error {
public: ConversionLimit() : std::runtime_error("representation conversion budget exhausted") {}
};
// f(x) = sum_s coefficient[s] (-1)^(s dot x); masks use scope positions.
class WalshSpectrum final {
public:
    WalshSpectrum(std::vector<Integer> variables, std::map<Integer,Number> coefficients, optimization::Policy policy = {});
    static WalshSpectrum from_sparse(const Factor&, std::size_t work_limit, optimization::Policy policy = {});
    const std::vector<Integer>& variables() const { return variables_; }
    const std::map<Integer,Number>& coefficients() const { return coefficients_; }
    Number at(const Integer& assignment) const;
    WalshSpectrum multiplied(const WalshSpectrum&,optimization::Policy policy = {}) const;
    WalshSpectrum summed(const Integer& variable,optimization::Policy policy = {}) const;
    Factor sparse(std::size_t work_limit, optimization::Policy policy = {}) const;
private:
    std::vector<Integer> variables_;
    std::map<Integer,Number> coefficients_;
};
} // namespace carrier
