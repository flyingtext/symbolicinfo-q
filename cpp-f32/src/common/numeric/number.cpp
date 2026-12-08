#include "contraction/deferred/back/exact-identity-products/strategy.hpp"
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include <charconv>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <utility>

namespace carrier {
namespace {
void finite(const Real& value) {
    if (!std::isfinite(value))
        throw std::domain_error("non-finite numbers are not supported");
}
Real integer_real(const Integer& value) { return value.convert_to<Real>(); }
std::string format(const Real& value) {
    return format_real(value);
}
}

Real parse_real(std::string_view text) {
    std::string input(text); char* end=nullptr;
    const Real value=std::strtof(input.c_str(), &end);
    if(end==input.c_str() || end!=input.c_str()+input.size()) throw std::invalid_argument("invalid float32 text");
    finite(value); return value; // IEEE underflow rounds to a subnormal or zero.
}
std::string format_real(Real value) {
    char buffer[64];
    auto result=std::to_chars(buffer,buffer+sizeof(buffer),value,std::chars_format::general,std::numeric_limits<Real>::max_digits10);
    if(result.ec!=std::errc{}) throw std::runtime_error("float32 formatting failed");
    return std::string(buffer,result.ptr);
}
Number::Number(Integer value) : value_(std::move(value)) {}
Number::Number(Real value) : value_(std::move(value)) { finite(std::get<Real>(value_)); }
Number::Number(Complex value) : value_(std::move(value)) {
    finite(std::get<Complex>(value_).real);
    finite(std::get<Complex>(value_).imag);
}
Number Number::decimal(const std::string& text) { return Number(parse_real(text)); }
bool Number::is_integer() const noexcept { return std::holds_alternative<Integer>(value_); }
bool Number::is_zero() const {
    return std::visit([](const auto& value) {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Complex>)
            return value.real == 0 && value.imag == 0;
        else return value == 0;
    }, value_);
}
bool Number::is_one() const {
    return std::visit([](const auto& value) {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Complex>)
            return value.real == 1 && value.imag == 0;
        else return value == 1;
    }, value_);
}
Real Number::real() const {
    if (const auto* v = std::get_if<Integer>(&value_)) { auto result=integer_real(*v); finite(result); return result; }
    if (const auto* v = std::get_if<Real>(&value_)) return *v;
    throw std::domain_error("complex number is not a real scalar");
}
Complex Number::complex() const {
    if (const auto* v = std::get_if<Complex>(&value_)) return *v;
    return {real(), Real(0)};
}
std::string Number::str() const {
    if (const auto* v = std::get_if<Integer>(&value_)) return v->str();
    if (const auto* v = std::get_if<Real>(&value_)) return format(*v);
    const auto& v = std::get<Complex>(value_);
    return "(" + format(v.real) + "," + format(v.imag) + ")";
}
bool operator==(const Number& a, const Number& b) {
    if (a.is_integer() && b.is_integer())
        return std::get<Integer>(a.value_) == std::get<Integer>(b.value_);
    // Comparing an integer through Real would collapse distinct large integers.
    const auto integer_equal = [](const Integer& i, const Number& other) {
        const auto c = other.complex();
        // Compare zero directly and keep large integer equality exact.
        if (i == 0) return c.real == 0 && c.imag == 0;
        // Reject mismatched magnitudes before converting a potentially enormous
        // exponent to a materialized integer. The final check still distinguishes
        // large integers that round to the same Real value.
        return c.imag == 0 && integer_real(i) == c.real && floor(c.real) == c.real
            && Integer(c.real) == i;
    };
    if (a.is_integer()) return integer_equal(std::get<Integer>(a.value_), b);
    if (b.is_integer()) return integer_equal(std::get<Integer>(b.value_), a);
    return a.complex() == b.complex();
}
Number operator+(const Number& a, const Number& b) {
    if (a.is_integer() && b.is_integer())
        return Number(Integer(std::get<Integer>(a.value_) + std::get<Integer>(b.value_)));
    if (std::holds_alternative<Complex>(a.value_) || std::holds_alternative<Complex>(b.value_)) {
        auto x = a.complex(), y = b.complex();
        return Complex{x.real + y.real, x.imag + y.imag};
    }
    return Real(a.real() + b.real());
}
Number operator-(const Number& a) {
    if (a.is_integer()) return Integer(-std::get<Integer>(a.value_));
    if (const auto* v = std::get_if<Real>(&a.value_)) return Real(-*v);
    auto v = a.complex();
    return Complex{-v.real, -v.imag};
}
Number operator-(const Number& a, const Number& b) { return a + (-b); }
Number Number::multiply(const Number& a,const Number& b,bool structural_identities) {
    return optimization::ProductArithmetic::multiply(a,b,structural_identities);
}
Number operator*(const Number& a,const Number& b) { return Number::multiply(a,b); }
Number operator/(const Number& a, const Number& b) {
    if (b.is_zero()) throw std::domain_error("division by zero");
    if (a.is_integer() && b.is_integer()) {
        const auto& x = std::get<Integer>(a.value_);
        const auto& y = std::get<Integer>(b.value_);
        if (x % y == 0) return Integer(x / y);
        return Number((boost::multiprecision::cpp_rational(x)/y).convert_to<Real>());
    }
    if (std::holds_alternative<Complex>(a.value_) || std::holds_alternative<Complex>(b.value_)) {
        auto x = a.complex(), y = b.complex();
        return finite_complex_quotient(x,y);
    }
    return Real(a.real() / b.real());
}
} // namespace carrier
