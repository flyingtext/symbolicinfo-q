#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
circuit::Rewrite lift_diagonal_region(const CarrierSlice&,std::size_t);
circuit::Rewrite lift_bounded_region(const CarrierSlice&,std::size_t);
}
