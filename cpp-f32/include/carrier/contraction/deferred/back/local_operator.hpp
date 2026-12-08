#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include <span>
namespace carrier {
// Bounded production kernel, independent of the reference evaluator. Row-major operator.
std::vector<Number> local_operation_matrix(const QuantumOperation&,std::size_t,optimization::Policy);
std::vector<Number> local_slice_matrix(const CarrierSlice&,std::size_t cells);
Integer local_slice_cost(const CarrierSlice&);
}
