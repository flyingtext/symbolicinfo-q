#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
namespace carrier {
// Snapshot owns initialization and layer metadata as well as the complete graph.
struct CircuitSliceProgram {
    QuantumCircuit circuit;
    SliceGraph graph;
};
struct CircuitSliceMemo {
    optimization::Policy policy;
    std::shared_ptr<const CircuitSliceProgram> program;
};
class CircuitSliceFront final {
public:
    static CircuitSliceProgram prepare(const QuantumCircuit&, optimization::Policy = {}, Integer revision = 0);
};
}
