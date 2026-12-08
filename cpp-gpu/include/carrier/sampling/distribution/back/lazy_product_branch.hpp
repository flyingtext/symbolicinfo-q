#include "carrier/sampling/distribution/back/conditional-active-pairs/strategy.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/optimization/policy.hpp"
#pragma once
#include "carrier/representation/distribution/middle/product_mass_source.hpp"
#include <mutex>
#include <functional>
namespace carrier::optimization {class SelectedChild;}
namespace carrier::optimization {class CertifiedChoice;class CompleteChoice;}
namespace carrier {
class LazyProductBranch final {
public:
    struct Choice {bool high,deterministic;};
    LazyProductBranch(std::shared_ptr<const ProductMassSource>,Integer mask,Integer pattern,std::size_t bit,optimization::Policy policy={});
    std::shared_ptr<LazyProductBranch> child(bool high, bool* created=nullptr) const;
    Choice choose(const std::function<Real()>& uniform) const;
private:
    Choice choose_impl(const std::function<Real()>&,bool) const;
    friend class optimization::CertifiedChoice;
    friend class optimization::CompleteChoice;
    LazyProductBranch(std::shared_ptr<const ProductMassSource>,Integer,Integer,std::size_t,std::vector<ExactComplex>,optimization::Policy);
    std::vector<ExactComplex> coefficients_;
    bool prefix_=false;
    mutable std::array<std::shared_ptr<LazyProductBranch>,2> children_;
    using Pair=optimization::InterferencePair;
    std::shared_ptr<const ProductMassSource> source_;
    Integer mask_,pattern_;
    std::size_t bit_;
    optimization::Policy optimizations_;
    std::shared_ptr<LazyProductBranch> selected_child(bool,bool*) const;
    friend class optimization::SelectedChild;
    std::vector<Pair> pairs_;
    mutable std::array<Rational,2> partial_,remaining_;
    mutable std::size_t next_=0;
    mutable std::mutex mutex_;
    mutable bool intervals_checked_=false;
    mutable std::optional<std::array<std::array<Rational,2>,2>> bounded_masses_;
    void prepare_intervals() const;
    Rational contribution(const Pair&,bool high) const;
};
}
