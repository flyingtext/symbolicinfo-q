#pragma once
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier {
// Bounded contiguous local tensor kernel; numeric cells preserve the Number variant.
class DenseContraction final {
public:
    static std::optional<AdaptiveFactor> apply(const std::vector<AdaptiveFactor>&,
        const Integer& eliminated,const RepresentationPolicy&,std::size_t max_axes=10);
};
}
