#include "carrier/common/numeric/exact_complex.hpp"
namespace carrier {
std::optional<Rational> exact_decimal(const Real& value) {
    // Exact dyadic value of binary32, including subnormals (not its decimal rendering).
    if(!std::isfinite(value)) return {};
    if(value==0) return Rational(0);
    int exponent=0;
    const Real fraction=std::frexp(value,&exponent);
    Integer mantissa=static_cast<int>(std::ldexp(fraction,24));
    exponent-=24;
    if(exponent>=0) return Rational(Integer(mantissa<<exponent));
    return Rational(mantissa)/Integer(Integer(1)<<(-exponent));
}
Real decimal_value(const Rational& value) {return value.convert_to<Real>();}

Number ExactComplex::number() const {
    if(imag==0) {
        if(denominator(real)==1) return Number(numerator(real));
        return Number(decimal_value(real));
    }
    return Number(Complex{decimal_value(real),decimal_value(imag)});
}
std::optional<ExactComplex> ExactComplex::from(const Number& number) {
    if(const auto* integer=std::get_if<Integer>(&number.value())) return ExactComplex{Rational(*integer),0};
    const auto value=number.complex();auto real=exact_decimal(value.real),imag=exact_decimal(value.imag);
    if(!real || !imag) return {};
    return ExactComplex{*real,*imag};
}
Rational sqrt_upper(const Rational& value) {
    if(value<0) throw std::domain_error("negative squared bound");
    const Integer product=numerator(value)*denominator(value);
    Integer root=sqrt(product);if(root*root<product) ++root;
    return Rational(root)/denominator(value);
}
}
