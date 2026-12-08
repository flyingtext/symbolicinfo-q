#pragma once
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
namespace carrier {
class PhaseSliceLifting final {
public:
    static bool profitable(const Integer& support_width, const Integer& exact_terms,
        const Integer& work, const optimization::Policy&, PhaseRejection* = nullptr);
    static CarrierSlice apply(const CarrierSlice&);
};
}
