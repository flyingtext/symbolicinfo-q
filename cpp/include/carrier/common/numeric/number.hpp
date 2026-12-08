#pragma once

#include <boost/multiprecision/cpp_dec_float.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <concepts>
#include <string>
#include <variant>

namespace carrier {

using Integer = boost::multiprecision::cpp_int;
// Fixed per-type precision: no process-wide precision setting or mutable context.
using Real = boost::multiprecision::number<boost::multiprecision::cpp_dec_float<100>>;

struct Complex {
    Real real;
    Real imag;
    bool operator==(const Complex&) const = default;
};

class Number {
public:
    using Value = std::variant<Integer, Real, Complex>;
    Number() : value_(Integer(0)) {}
    template<std::integral T> Number(T value) : value_(Integer(value)) {}
    Number(float) = delete;
    Number(double) = delete;
    Number(long double) = delete;
    Number(Integer value);
    Number(Real value);
    Number(Complex value);
    // Decimal text avoids an intermediate binary float/double rounding.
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
