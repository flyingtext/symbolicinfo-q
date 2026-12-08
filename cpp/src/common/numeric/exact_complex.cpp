#include "carrier/common/numeric/exact_complex.hpp"
namespace carrier {
std::optional<Rational> exact_decimal(const Real& value) {
    // Keep decimal zero canonical before applying an integer scale.
    if(value==0) return Rational(0);
    // Decline excessive decimal expansion; callers preserve their original path.
    auto text=value.str(std::numeric_limits<Real>::max_digits10,std::ios_base::scientific);
    auto at=text.find('e');if(at==std::string::npos) return {};
    Integer exponent=0;bool exponent_negative=false;
    for(char c:text.substr(at+1)) {
        if(c=='-') {exponent_negative=true;continue;}if(c=='+') continue;
        if(c<'0'||c>'9') return {};
        exponent=exponent*10+(c-'0');
    }
    if(exponent_negative) exponent=-exponent;
    if(exponent>4096 || exponent<-4096) return {};
    Integer mantissa=0;bool negative=false,decimal=false;std::size_t fractional=0;
    for(char c:text.substr(0,at)) {
        if(c=='-') {negative=true;continue;}if(c=='+') continue;
        if(c=='.') {decimal=true;continue;}
        if(c<'0'||c>'9') return {};
        mantissa=mantissa*10+(c-'0');if(decimal) ++fractional;
    }
    if(negative) mantissa=-mantissa;
    exponent-=fractional;
    Rational result(mantissa);
    Integer scale=1;
    const auto count=abs(exponent).convert_to<std::size_t>();
    for(std::size_t i=0;i<count;++i) scale*=10;
    if(exponent<0) result/=scale;else result*=scale;
    return result;
}
Real decimal_value(const Rational& value) {return numerator(value).convert_to<Real>()/denominator(value).convert_to<Real>();}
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
