#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
namespace carrier {
// Numeric kernel for a prepared phase payload; performs no circuit recognition.
Factor phase_slice_diagonal(const CarrierSlice&);
struct DiagonalSliceBinding {
    Factor diagonal;
    std::vector<Gate> residual;
    std::vector<Integer> targets;
};
// Bind a lifted diagonal slice to the current physical wires. Its residual gates
// remain ordered and are executed by the caller after inserting the factor.
DiagonalSliceBinding bind_diagonal_slice(const CarrierSlice&, const std::vector<Integer>& wires, bool conjugated = false);
}
