#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <cmath>
#include <cstddef>
namespace carrier::optimization {
// Compile-time Command; a rebuilt kernel selects its arithmetic contract.
// Structural zero/one correction and finite checks remain at the caller boundary.
class FusedPackedProduct final : public StageAction<Semantic::deferred, Engine::contraction> {
public:
    template<class Lanes>
    static void apply(const Lanes& a, const Lanes& b, Lanes& out) {
        for (std::size_t i=0; i<out.real.size(); ++i) {
            out.real[i]=std::fma(a.real[i], b.real[i], -a.imag[i]*b.imag[i]);
            out.imag[i]=std::fma(a.real[i], b.imag[i], a.imag[i]*b.real[i]);
        }
    }
};
}
