#pragma once
#include "carrier/common/circuit/registry.hpp"
#include "carrier/representation/deferred/middle/product_update.hpp"
namespace carrier {
// General aI+b tensor-product operator, including wide reflections. No dense matrix.
CarrierSlice product_update_slice(const CarrierSlice&,const ProductUpdate&,std::size_t);
circuit::Rewrite lower_product_update(const CarrierSlice&,std::size_t);
}
