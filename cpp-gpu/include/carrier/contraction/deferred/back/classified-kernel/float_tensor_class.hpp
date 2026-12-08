#pragma once
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include <algorithm>
#include <span>
#include <vector>

namespace carrier {
// Facts are collected while writing a tensor, and travel with memoized cells.
struct FloatTensorClass {
    bool real = true, unit = true;
    void observe(Complex z) {
        real = real && z.imag == 0;
        unit = unit && ((z.imag == 0 && (z.real == 1 || z.real == -1)) ||
                        (z.real == 0 && (z.imag == 1 || z.imag == -1)));
    }
    Complex multiply(Complex a, Complex b) const {
        if (real) {
            const Real re = unit ? (b.real == 1 ? a.real : -a.real) : a.real * b.real;
            const Real im = unit ? (b.real == 1 ? a.imag : -a.imag) : a.imag * b.real;
            return {re - signed_zero_product(a.imag, b.imag), signed_zero_product(a.real, b.imag) + im};
        }
        if (unit)
            return finite_complex_product(a, b);
        return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
    }
};
} // namespace carrier
