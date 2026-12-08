#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier {
circuit::Rewrite lower_shared_control(const CarrierSlice&,std::size_t);
circuit::Rewrite lower_affine_permutation(const CarrierSlice&,std::size_t);
}
