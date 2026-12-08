#include "carrier/sampling/distribution/back/lazy-prefix/proxy.hpp"
#pragma once
#include "carrier/common/numeric/exact_complex.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"
#include <atomic>
namespace carrier {
class LazyProductBranch;
class ProductMassSource final {
public:
    struct Stats {Integer cross_terms,skipped_terms,decisions;};
    static std::shared_ptr<const ProductMassSource> compile(const ProductStateSum&,optimization::Policy policy={});
    Stats stats() const;
    std::size_t prefix_units() const {return prefixes_.units();}
private:
    struct Term {ExactComplex scale;std::vector<std::array<ExactComplex,2>> wires;};
    std::vector<Term> terms_;
    std::size_t qubits_=0;
    optimization::ProductPrefixes prefixes_;
    mutable std::atomic<std::size_t> retained_units_=0;
    mutable std::atomic<std::size_t> cross_=0,skipped_=0,decisions_=0;
    friend class LazyProductBranch;
};
}
