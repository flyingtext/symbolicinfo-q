#pragma once
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <span>
namespace carrier {
// Packs independent local tensors; no circuit-wide state vector is materialized.
class WebGpuDenseContraction final {
public:
    static std::vector<std::optional<AdaptiveFactor>> apply(
        std::span<const std::vector<AdaptiveFactor>> inputs,
        std::span<const Integer> eliminated,const RepresentationPolicy&,std::size_t max_axes=10);
};
}
