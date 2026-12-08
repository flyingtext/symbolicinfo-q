#pragma once
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization { class CachedUnboxing; class GenericNumbers; }
namespace carrier {
// Bounded contiguous local tensor kernel; all numeric cells remain Boost Number.
class DenseContraction final {
public:
    struct Stats {std::size_t input_reads=0,unboxed_values=0;bool typed=false;};
    static std::optional<AdaptiveFactor> apply(const std::vector<AdaptiveFactor>&,
        const Integer& eliminated,const RepresentationPolicy&,std::size_t max_axes=10,Stats* stats=nullptr);
private:
    friend class optimization::CachedUnboxing;
    friend class optimization::GenericNumbers;
    static std::optional<AdaptiveFactor> apply_impl(const std::vector<AdaptiveFactor>&,const Integer&,const RepresentationPolicy&,std::size_t,bool,Stats*);
};
}
