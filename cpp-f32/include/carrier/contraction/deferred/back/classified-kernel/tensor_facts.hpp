#pragma once
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
namespace carrier {
// Collected while writing cells; no separate classification pass is required.
struct TensorFacts {
    int exponent=std::numeric_limits<int>::min();
    bool real_storage=true, nonzero=true, nonone=true;
    void observe(const Number& value) {
        exponent=std::max(exponent,BinaryScale::exponent(value));
        real_storage &= std::holds_alternative<Real>(value.value());
        nonzero &= !value.is_zero();nonone &= !value.is_one();
    }
    void merge(const TensorFacts& other) {
        exponent=std::max(exponent,other.exponent);
        real_storage &= other.real_storage;nonzero &= other.nonzero;nonone &= other.nonone;
    }
    Number multiply(const Number& a,const Number& b,bool structural_identities=true) const {
        if(real_storage && nonzero && nonone) {
            const auto& y=std::get<Real>(b.value());
            if(const auto* x=std::get_if<Real>(&a.value())) return Number(Real(*x*y));
            if(const auto* x=std::get_if<Complex>(&a.value())) {
                if(structural_identities && (a.is_zero() || a.is_one())) return Number::multiply(a,b,true);
                return finite_complex_product(*x,Complex{y,0});
            }
            if(structural_identities && a.is_one()) return b;
            return Number(Real(a.real()*y));
        }
        return Number::multiply(a,b,structural_identities);
    }
};
}
