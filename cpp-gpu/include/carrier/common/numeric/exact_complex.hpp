#pragma once
#include "carrier/common/numeric/number.hpp"
#include <optional>
namespace carrier {
using Rational=boost::multiprecision::cpp_rational;
// Exact rational interpretation of finite stored decimal coefficients.
struct ExactComplex {
    Rational real=0,imag=0;
    bool operator==(const ExactComplex&) const = default;
    bool zero() const {return real==0 && imag==0;}
    Rational norm() const {return real*real+imag*imag;}
    ExactComplex conjugated() const {return {real,-imag};}
    Number number() const;
    static std::optional<ExactComplex> from(const Number&);
    friend ExactComplex operator+(const ExactComplex&a,const ExactComplex&b) {return {a.real+b.real,a.imag+b.imag};}
    friend ExactComplex operator-(const ExactComplex&a,const ExactComplex&b) {return {a.real-b.real,a.imag-b.imag};}
    friend ExactComplex operator*(const ExactComplex&a,const ExactComplex&b) {return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
    friend ExactComplex operator/(const ExactComplex&a,const ExactComplex&b) {
        if(b.zero()) throw std::domain_error("zero exact divisor");
        auto z=a*b.conjugated();auto n=b.norm();return {z.real/n,z.imag/n};
    }
};
std::optional<Rational> exact_decimal(const Real&);
Real decimal_value(const Rational&);
Rational sqrt_upper(const Rational&);
}
