#include "contraction/deferred/back/exact-identity-products/strategy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <boost/math/special_functions/fpclassify.hpp>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

namespace carrier {
namespace {
void finite(const Real &value) {
    if (!boost::math::isfinite(value))
        throw std::domain_error("non-finite numbers are not supported");
}
Real integer_real(const Integer &value) {
    // All int64 values are exactly representable at 100 decimal digits.
    if (value >= std::numeric_limits<std::int64_t>::min() &&
        value <= std::numeric_limits<std::int64_t>::max())
        return Real(value.convert_to<std::int64_t>());
    // Retain the existing decimal conversion and rounding for arbitrary integers.
    // Bounded thread-owned constants avoid repeated formatting/parsing.
    thread_local std::deque<std::pair<Integer, Real>> cache;
    for (const auto &[key, real] : cache)
        if (key == value)
            return real;
    Real result(value.str());
    if (boost::multiprecision::msb(value < 0 ? -value : value) < 4096) {
        if (cache.size() == 32)
            cache.pop_front();
        cache.emplace_back(value, result);
    }
    return result;
}
std::string format(const Real &value) {
    return value.str(std::numeric_limits<Real>::max_digits10, std::ios_base::fmtflags(0));
}
} // namespace

Number::Number(Integer value) : value_(std::move(value)) {}
Number::Number(Real value) : value_(std::move(value)) { finite(std::get<Real>(value_)); }
Number::Number(Complex value) : value_(std::move(value)) {
    finite(std::get<Complex>(value_).real);
    finite(std::get<Complex>(value_).imag);
}
Number Number::decimal(const std::string &text) { return Number(Real(text)); }
bool Number::is_integer() const noexcept { return std::holds_alternative<Integer>(value_); }
bool Number::is_zero() const {
    return std::visit(
        [](const auto &value) {
            if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Complex>)
                return value.real == 0 && value.imag == 0;
            else
                return value == 0;
        },
        value_);
}
bool Number::is_one() const {
    return std::visit(
        [](const auto &value) {
            if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Complex>)
                return value.real == 1 && value.imag == 0;
            else
                return value == 1;
        },
        value_);
}
Real Number::real() const {
    if (const auto *v = std::get_if<Integer>(&value_))
        return integer_real(*v);
    if (const auto *v = std::get_if<Real>(&value_))
        return *v;
    throw std::domain_error("complex number is not a real scalar");
}
Complex Number::complex() const {
    if (const auto *v = std::get_if<Complex>(&value_))
        return *v;
    return {real(), Real(0)};
}
std::string Number::str() const {
    if (const auto *v = std::get_if<Integer>(&value_))
        return v->str();
    if (const auto *v = std::get_if<Real>(&value_))
        return format(*v);
    const auto &v = std::get<Complex>(value_);
    return "(" + format(v.real) + "," + format(v.imag) + ")";
}
bool operator==(const Number &a, const Number &b) {
    if (a.is_integer() && b.is_integer())
        return std::get<Integer>(a.value_) == std::get<Integer>(b.value_);
    // Comparing an integer through Real would collapse distinct large integers.
    const auto integer_equal = [](const Integer &i, const Number &other) {
        const auto c = other.complex();
        // Boost 1.83's generic decimal->integer conversion negates an INT_MIN
        // exponent sentinel for zero. Equality needs no conversion in this case.
        if (i == 0)
            return c.real == 0 && c.imag == 0;
        // Reject mismatched magnitudes before converting a potentially enormous
        // exponent to a materialized integer. The final check still distinguishes
        // large integers that round to the same Real value.
        return c.imag == 0 && integer_real(i) == c.real && floor(c.real) == c.real &&
               c.real.convert_to<Integer>() == i;
    };
    if (a.is_integer())
        return integer_equal(std::get<Integer>(a.value_), b);
    if (b.is_integer())
        return integer_equal(std::get<Integer>(b.value_), a);
    return a.complex() == b.complex();
}
Number operator+(const Number &a, const Number &b) {
    if (a.is_integer() && b.is_integer())
        return Number(Integer(std::get<Integer>(a.value_) + std::get<Integer>(b.value_)));
    if (std::holds_alternative<Complex>(a.value_) || std::holds_alternative<Complex>(b.value_)) {
        auto x = a.complex(), y = b.complex();
        return Complex{x.real + y.real, x.imag + y.imag};
    }
    return Real(a.real() + b.real());
}
Number operator-(const Number &a) {
    if (a.is_integer())
        return Integer(-std::get<Integer>(a.value_));
    if (const auto *v = std::get_if<Real>(&a.value_))
        return Real(-*v);
    auto v = a.complex();
    return Complex{-v.real, -v.imag};
}
Number operator-(const Number &a, const Number &b) { return a + (-b); }
Number Number::multiply(const Number& a,const Number& b,bool structural_identities) {
    return optimization::ProductArithmetic::multiply(a,b,structural_identities);
}
Number operator*(const Number& a,const Number& b) { return Number::multiply(a,b); }
Number operator/(const Number &a, const Number &b) {
    if (b.is_zero())
        throw std::domain_error("division by zero");
    if (a.is_integer() && b.is_integer()) {
        const auto &x = std::get<Integer>(a.value_);
        const auto &y = std::get<Integer>(b.value_);
        if (x % y == 0)
            return Integer(x / y);
    }
    if (std::holds_alternative<Complex>(a.value_) || std::holds_alternative<Complex>(b.value_)) {
        auto x = a.complex(), y = b.complex();
        Real d = y.real * y.real + y.imag * y.imag;
        return Complex{(x.real * y.real + x.imag * y.imag) / d, (x.imag * y.real - x.real * y.imag) / d};
    }
    return Real(a.real() / b.real());
}
} // namespace carrier
