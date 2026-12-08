#pragma once

#include <cmath>
#include <limits>
#include <string_view>
#include <boost/multiprecision/cpp_int.hpp>
#include <concepts>
#include <string>
#include <variant>

namespace carrier {

using Integer = boost::multiprecision::cpp_int;
// All numerical floating-point storage and arithmetic use IEEE binary32.
using Real = float;
static_assert(sizeof(Real)==4 && std::numeric_limits<Real>::is_iec559 && std::numeric_limits<Real>::digits==24);
using std::abs; using std::sqrt; using std::sin; using std::cos; using std::acos;
using std::atan2; using std::floor; using std::pow;
Real parse_real(std::string_view text);
std::string format_real(Real value);

struct Complex {
    Real real = 0;
    Real imag = 0;
    bool operator==(const Complex&) const = default;
};

class Number {
public:
    using Value = std::variant<Integer, Real, Complex>;
    Number() : value_(Integer(0)) {}
    template<std::integral T> Number(T value) : value_(Integer(value)) {}
    Number(double) = delete;
    Number(long double) = delete;
    Number(Integer value);
    Number(Real value);
    Number(Complex value);
    // Parse directly to binary32 without a double intermediate.
    static Number decimal(const std::string& text);
    static Number multiply(const Number&, const Number&, bool structural_identities = true);
    const Value& value() const noexcept { return value_; }
    bool is_integer() const noexcept;
    bool is_zero() const;
    bool is_one() const;
    Real real() const;
    Complex complex() const;
    std::string str() const;

    friend Number operator+(const Number&, const Number&);
    friend Number operator-(const Number&, const Number&);
    friend Number operator*(const Number&, const Number&);
    friend Number operator/(const Number&, const Number&);
    friend Number operator-(const Number&);
    friend bool operator==(const Number&, const Number&);

private:
    Value value_;
};

} // namespace carrier
