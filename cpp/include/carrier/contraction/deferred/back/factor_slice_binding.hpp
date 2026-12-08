#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include <functional>
namespace carrier {
struct FactorSliceBinding { std::vector<Factor> factors; std::vector<Integer> outputs; };
FactorSliceBinding bind_factor_slice(const CarrierSlice&,const std::vector<Integer>&,bool,const std::function<Integer()>&);
}
