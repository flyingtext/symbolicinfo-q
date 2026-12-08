#pragma once
#include "carrier/representation/deferred/front/quantum_circuit.hpp"
namespace carrier {
class DiagonalMixerKernel;
// All specialized execution is selected from a prepared common SliceGraph.
std::shared_ptr<DiagonalMixerKernel> compile_slice_execution(const QuantumCircuit&,
    std::size_t extra_bytes_per_state=0,bool point_queries=false,optimization::Policy policy={});
}
