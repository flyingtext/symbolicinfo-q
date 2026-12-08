#include "carrier/sampling/distribution/back/conditional-active-pairs/strategy.hpp"
#include "carrier/common/optimization/policy.hpp"
#pragma once
#include "carrier/representation/distribution/middle/product_mass_source.hpp"
#include <mutex>
#include <functional>
namespace carrier::optimization {class CertifiedChoice;class CompleteChoice;}
namespace carrier {
class LazyProductBranch final {
public:
    struct Choice {bool high,deterministic;};
    LazyProductBranch(std::shared_ptr<const ProductMassSource>,Integer mask,Integer pattern,std::size_t bit,optimization::Policy policy={});
    Choice choose(const std::function<Real()>& uniform) const;
private:
    Choice choose_impl(const std::function<Real()>&,bool) const;
    friend class optimization::CertifiedChoice;
    friend class optimization::CompleteChoice;
    using Pair=optimization::InterferencePair;
    std::shared_ptr<const ProductMassSource> source_;
    Integer mask_,pattern_;
    std::size_t bit_;
    optimization::Policy optimizations_;
    std::vector<Pair> pairs_;
    mutable std::array<Rational,2> partial_,remaining_;
    mutable std::size_t next_=0;
    mutable std::mutex mutex_;
    Rational contribution(const Pair&,bool high) const;
};
}
