#pragma once
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier {
// Bounded contiguous local tensor kernel; numeric cells retain the Number contract.
class DenseContraction final {
public:
    static std::optional<AdaptiveFactor> apply(const std::vector<AdaptiveFactor>&,
        const Integer& eliminated,const RepresentationPolicy&,std::size_t max_axes=10,bool allow_gpu=true);
};
}
