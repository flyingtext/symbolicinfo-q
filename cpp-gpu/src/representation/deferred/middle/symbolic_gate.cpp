#include "representation/deferred/middle/symbolic-phase-constants/command.hpp"
#include "representation/deferred/middle/symbolic-owned-identity/strategy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "representation/deferred/middle/symbolic-fusion/strategy.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
namespace carrier {
namespace {
using Coefficient=SymbolicGateScalar::Coefficient;
Coefficient multiply(const Coefficient& a,const Coefficient& b) {
    return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};
}
SymbolicReal expression(const SymbolicReal::Polynomial& terms) {
    SymbolicReal result;
    for(const auto& [monomial,c]:terms) {
        auto value=SymbolicReal::rational(c)*SymbolicReal::root(monomial.second);
        auto power=SymbolicReal::pi();Integer exponent=monomial.first;
        while(exponent!=0) {if((exponent&1)!=0) value=value*power;exponent>>=1;if(exponent!=0) power=power*power;}
        result=result+value;
    }
    return result;
}
}
void SymbolicGateScalar::add(SymbolicReal phase,Coefficient coefficient,optimization::Policy policy) {
    optimization::SymbolicPhaseConstants::normalize(phase,coefficient,policy);
    if(coefficient.real.zero() && coefficient.imag.zero()) return;
    auto& current=terms_[phase.terms()];current.real=current.real+coefficient.real;current.imag=current.imag+coefficient.imag;
    const auto real_size=current.real.terms().size(),imag_size=current.imag.terms().size();
    if(current.real.zero() && current.imag.zero()) terms_.erase(phase.terms());
    if(terms_.size()>64 || real_size>64 || imag_size>64)
        throw std::length_error("symbolic local term budget");
}
SymbolicGateScalar::SymbolicGateScalar(Rational r,Rational i) {add({}, {SymbolicReal::rational(r),SymbolicReal::rational(i)});}
SymbolicGateScalar SymbolicGateScalar::radical(SymbolicReal r) {SymbolicGateScalar value;value.add({}, {std::move(r),{}});return value;}
SymbolicGateScalar SymbolicGateScalar::phase(SymbolicReal p,optimization::Policy policy) {SymbolicGateScalar value;value.add(std::move(p),{SymbolicReal::rational(1),{}},policy);return value;}
SymbolicGateScalar SymbolicGateScalar::sum(SymbolicGateScalar a,const SymbolicGateScalar& b,optimization::Policy policy) {
    return optimization::SymbolicOwnedIdentity(policy).sum(std::move(a),b,[policy](auto& target,const auto& source) {
        for(const auto& [p,c]:source.terms_)target.add(expression(p),c,policy);
    });
}
SymbolicGateScalar operator+(SymbolicGateScalar a,const SymbolicGateScalar& b) {
    return SymbolicGateScalar::sum(std::move(a),b);
}
SymbolicGateScalar SymbolicGateScalar::product(const SymbolicGateScalar& a,const SymbolicGateScalar& b,optimization::Policy policy) {
    static const SymbolicGateScalar one(1);
    return optimization::SymbolicOwnedIdentity(policy).product(a,b,one,[policy](const auto& left,const auto& right) {
        if(left.terms_.size()*right.terms_.size()>256)throw std::length_error("symbolic product budget");
        SymbolicGateScalar result;
        for(const auto& [p,c]:left.terms_)for(const auto& [q,d]:right.terms_)result.add(expression(p)+expression(q),multiply(c,d),policy);
        return result;
    });
}
SymbolicGateScalar operator*(const SymbolicGateScalar& a,const SymbolicGateScalar& b) {
    return SymbolicGateScalar::product(a,b);
}
SymbolicGateScalar SymbolicGateScalar::conjugated(optimization::Policy policy) const {
    SymbolicGateScalar result;for(const auto& [p,c]:terms_) result.add(-expression(p),{c.real,-c.imag},policy);return result;
}
Number SymbolicGateScalar::number(optimization::Policy policy) const {
    const optimization::NumberProduct product(policy);
    Number result;
    for(const auto& [p,c]:terms_) result=result+product(Number(Complex{c.real.evaluate(policy),c.imag.evaluate(policy)}),Number(expression(p).cis(policy)));
    return result;
}
std::shared_ptr<const SymbolicGateMatrix> SymbolicGateMatrix::simple(const std::vector<Number>& values) {
    if(values.size()>256) return {};
    // Recognize only small rational input coefficients, never approximate roots/pi.
    for(const auto& value:values) {
        const auto z=value.complex();
        for(const Real& x:{z.real,z.imag}) if(abs(x)>16 || floor(Real(x*16))!=x*16) return {};
    }
    auto result=std::make_shared<SymbolicGateMatrix>();
    for(const auto& value:values) {const auto z=ExactComplex::from(value);if(!z) return {};result->cells.emplace_back(z->real,z->imag);}
    return result;
}
std::shared_ptr<const SymbolicGateMatrix> SymbolicGateMatrix::multiply(const SymbolicGateMatrix& a,const SymbolicGateMatrix& b,optimization::Policy policy) {
    return optimization::symbolic_fusion(policy).execute({a,b,policy});
}
std::shared_ptr<const SymbolicGateMatrix> SymbolicGateMatrix::adjoint(optimization::Policy policy) const {
    auto result=std::make_shared<SymbolicGateMatrix>();result->cells.resize(cells.size());
    const auto dim=Integer(sqrt(Integer(cells.size()))).convert_to<std::size_t>();
    if(dim==0 || dim*dim!=cells.size()) throw std::invalid_argument("invalid symbolic matrix shape");
    for(std::size_t r=0;r<dim;++r) for(std::size_t c=0;c<dim;++c) result->cells[r*dim+c]=cells[c*dim+r].conjugated(policy);
    return result;
}
std::vector<Number> SymbolicGateMatrix::numbers(optimization::Policy policy) const {
    std::vector<Number> result;for(const auto& c:cells) result.push_back(c.number(policy));return result;
}
}
