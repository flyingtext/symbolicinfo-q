#pragma once
#include "carrier/common/numeric/exact_complex.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <map>
#include <memory>
namespace carrier {
// Immutable exact polynomial in pi and positive integer radicals, with rational
// coefficients. Evaluation is deferred; decimal input never implies a pi identity.
class SymbolicReal final {
public:
    using Monomial=std::pair<Integer,Integer>; // pi power, radicand
    using Polynomial=std::map<Monomial,Rational>;
    SymbolicReal();
    static SymbolicReal rational(Rational);
    static SymbolicReal pi();
    static SymbolicReal root(Integer radicand);
    bool zero() const {return terms_->empty();}
    Real evaluate(optimization::Policy policy = {}) const;
    Complex cis(optimization::Policy policy = {}) const;
    SymbolicReal phase_reduced(optimization::Policy policy = {}) const;
    const Polynomial& terms() const {return *terms_;}
    bool operator==(const SymbolicReal& b) const {return *terms_==*b.terms_;}
    friend SymbolicReal operator+(const SymbolicReal&,const SymbolicReal&);
    friend SymbolicReal operator-(const SymbolicReal&,const SymbolicReal&);
    friend SymbolicReal operator-(const SymbolicReal&);
    friend SymbolicReal operator*(const SymbolicReal&,const SymbolicReal&);
private:
    explicit SymbolicReal(Polynomial);
    std::shared_ptr<const Polynomial> terms_;
};
}
