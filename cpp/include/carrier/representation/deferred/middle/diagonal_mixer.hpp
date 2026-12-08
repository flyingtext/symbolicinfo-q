#pragma once
#include "carrier/representation/deferred/middle/dense-phase-coefficients/strategy.hpp"
#include <array>
namespace carrier {
using MixerMatrix = std::array<Complex,4>;
struct DiagonalMixerLayer {
    PhasePolynomial phase;
    optimization::DensePhaseCoefficients numeric_phase;
    std::map<Integer,Real> log_scales;
    std::vector<MixerMatrix> output;
};
struct DiagonalMixerSlicePayload {
    std::vector<MixerMatrix> input;
    std::vector<DiagonalMixerLayer> layers;
    std::size_t phase_work=0;
    // Exact operator witness used by generic ket/bra binding and reference tools.
    std::shared_ptr<const std::vector<QuantumOperation>> fallback;
};
inline MixerMatrix mixer_identity(){return {Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}};}
inline MixerMatrix mixer_product(const MixerMatrix& a,const MixerMatrix& b){
    MixerMatrix c{};
    for(std::size_t y=0;y<2;++y)for(std::size_t x=0;x<2;++x)for(std::size_t k=0;k<2;++k){
        const auto l=a[y*2+k],r=b[k*2+x];
        c[y*2+x].real+=l.real*r.real-l.imag*r.imag;c[y*2+x].imag+=l.real*r.imag+l.imag*r.real;
    }
    return c;
}
}
