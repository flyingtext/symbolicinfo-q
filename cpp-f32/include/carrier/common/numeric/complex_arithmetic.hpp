#pragma once
#include "carrier/common/numeric/number.hpp"
#include <bit>
#include <algorithm>
namespace carrier {
inline Real signed_zero_product(Real a,Real b) {
    return std::bit_cast<Real>((std::bit_cast<std::uint32_t>(a)^std::bit_cast<std::uint32_t>(b))&0x80000000u);
}
// Inputs are finite (enforced by Number). Keep zero cross-term signs.
inline Complex finite_complex_product(Complex a,Complex b) {
    if(b.imag==0) {
        const auto re=b.real==1?a.real:b.real==-1?-a.real:a.real*b.real;
        const auto im=b.real==1?a.imag:b.real==-1?-a.imag:a.imag*b.real;
        return {re-signed_zero_product(a.imag,b.imag),signed_zero_product(a.real,b.imag)+im};
    }
    if(b.real==0 && (b.imag==1 || b.imag==-1)) {
        const auto re=b.imag==1?a.imag:-a.imag,im=b.imag==1?a.real:-a.real;
        return {signed_zero_product(a.real,b.real)-re,im+signed_zero_product(a.imag,b.real)};
    }
    return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};
}

// Finite inputs, nonzero divisor (checked by Number). Normalize each operand
// independently so neither the denominator's squares nor the numerator's sum
// can overflow. Powers of two introduce no normal-range rounding.
inline Complex finite_complex_quotient(Complex a,Complex b) {
    // Preserve tiny components and signed zeros when no cross terms are needed.
    if(b.imag==0) return {a.real/b.real,a.imag/b.real};
    if(b.real==0) return {a.imag/b.imag,-a.real/b.imag};
    if(a.real==0 && a.imag==0) return {0,0};
    const int ae=std::ilogb(std::max(abs(a.real),abs(a.imag)));
    const int be=std::ilogb(std::max(abs(b.real),abs(b.imag)));
    const Real ar=std::scalbn(a.real,-ae),ai=std::scalbn(a.imag,-ae);
    const Real br=std::scalbn(b.real,-be),bi=std::scalbn(b.imag,-be);
    const Real denominator=br*br+bi*bi;
    const Real real=(ar*br+ai*bi)/denominator;
    const Real imag=(ai*br-ar*bi)/denominator;
    // Keep the symmetric products separate: fusing just one side of an exact
    // cancellation can leave a spurious imaginary part, including for z/z.
    return {std::scalbn(real,ae-be),std::scalbn(imag,ae-be)};
}
}
