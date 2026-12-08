#pragma once
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
namespace carrier {
// Positive powers of two preserve ratios without a wider floating backend.
// Exponents are native math-library metadata, not simulation counters/keys.
class BinaryScale final {
public:
    static int exponent(const Number& value) {
        if(const auto* integer=std::get_if<Integer>(&value.value())) {
            if(*integer==0) return std::numeric_limits<int>::min();
            const Integer magnitude=*integer<0?-*integer:*integer;
            const auto bits=boost::multiprecision::msb(magnitude);
            if(bits>=static_cast<unsigned>(std::numeric_limits<int>::max()-1)) throw std::overflow_error("scale exponent out of range");
            return static_cast<int>(bits)+1;
        }
        const auto z=value.complex();const Real size=std::max(abs(z.real),abs(z.imag));
        if(size==0) return std::numeric_limits<int>::min();
        int result=0;using std::frexp;frexp(size,&result);return result;
    }
    static Number apply(const Number& value,int exponent) {
        if(value.is_zero() || exponent==0) return value;
        if(const auto* integer=std::get_if<Integer>(&value.value())) {
            boost::multiprecision::cpp_rational scaled(*integer);
            if(exponent>0) scaled/=Integer(Integer(1)<<exponent);
            else scaled*=Integer(Integer(1)<<(-exponent));
            return Number(scaled.convert_to<Real>());
        }
        using std::ldexp;
        if(const auto* real=std::get_if<Real>(&value.value())) return Number(Real(ldexp(*real,-exponent)));
        const auto z=value.complex();return Complex{Real(ldexp(z.real,-exponent)),Real(ldexp(z.imag,-exponent))};
    }
};
}
