#pragma once
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
namespace carrier {
struct AffinePathBit { Integer mask=0; bool offset=false; };
// Open operator support: (input,output)=boundary(parameters), with injective support.
// Value is 2^((input_width-rank)/2) * exp(i*pi*phase8/4) * i^Q(parameters).
// Q has mod-4 linear terms and even quadratic terms. No state/basis is selected.
struct QuadraticPath {
    std::size_t input_width=0;
    std::vector<AffinePathBit> boundary;
    std::vector<unsigned> linear;
    std::vector<Integer> edges; // symmetric adjacency, coefficient 2 for each i<j
    unsigned phase8=0;
    std::vector<std::size_t> pivots; // parameters bound to these external ports
    static QuadraticPath compile(std::span<const QuantumOperation>,std::size_t width,std::size_t cells);
};
}
