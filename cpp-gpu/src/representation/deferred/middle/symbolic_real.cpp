#include "representation/deferred/middle/symbolic-phase-constants/command.hpp"
#include "representation/deferred/middle/local-gate-and-symbolic-cache/proxy.hpp"
#include "carrier/representation/deferred/middle/symbolic_real.hpp"
namespace carrier {
namespace {
std::pair<Integer,Integer> radical(Integer n) {
    Integer scale=1;
    for(Integer divisor=2;divisor*divisor<=n && divisor<=10000;++divisor)
        while(n%(divisor*divisor)==0) {n/=divisor*divisor;scale*=divisor;}
    const Integer square=sqrt(n);
    if(square*square==n) {scale*=square;n=1;}
    return {scale,n};
}
Real power(Real base,Integer exponent) {
    Real result=1;
    while(exponent!=0) {if((exponent&1)!=0) result*=base;exponent>>=1;if(exponent!=0) base*=base;}
    return result;
}
}
SymbolicReal::SymbolicReal():terms_(std::make_shared<const Polynomial>()) {}
SymbolicReal::SymbolicReal(Polynomial terms) {
    std::erase_if(terms,[](const auto& entry){return entry.second==0;});
    terms_=std::make_shared<const Polynomial>(std::move(terms));
}
SymbolicReal SymbolicReal::rational(Rational value) {return SymbolicReal(Polynomial{{{0,1},std::move(value)}});}
SymbolicReal SymbolicReal::pi() {return SymbolicReal(Polynomial{{{1,1},1}});}
SymbolicReal SymbolicReal::root(Integer n) {
    if(n<0) throw std::domain_error("negative real radical");
    if(n==0) return {};
    const auto [scale,rest]=radical(std::move(n));return SymbolicReal(Polynomial{{{0,rest},Rational(scale)}});
}
SymbolicReal operator+(const SymbolicReal&a,const SymbolicReal&b) {
    auto result=a.terms();for(const auto& [term,value]:b.terms()) result[term]+=value;return SymbolicReal(std::move(result));
}
SymbolicReal operator-(const SymbolicReal&a) {
    auto result=a.terms();for(auto& [term,value]:result) {(void)term;value=-value;}return SymbolicReal(std::move(result));
}
SymbolicReal operator-(const SymbolicReal&a,const SymbolicReal&b) {return a+(-b);}
SymbolicReal operator*(const SymbolicReal&a,const SymbolicReal&b) {
    SymbolicReal::Polynomial result;
    for(const auto& [x,u]:a.terms()) for(const auto& [y,v]:b.terms()) {
        const auto [scale,rest]=radical(Integer(x.second*y.second));result[{x.first+y.first,rest}]+=u*v*scale;
    }
    return SymbolicReal(std::move(result));
}
Real SymbolicReal::evaluate(optimization::Policy policy) const {
    const Real pi=optimization::LocalGateConstant<Real>::get(policy.enabled("0011"),[]{return Real(acos(Real(-1)));});Real result=0;
    for(const auto& [term,value]:terms()) result+=decimal_value(value)*power(pi,term.first)*sqrt(term.second.convert_to<Real>());
    (void)Number(result);return result;
}
SymbolicReal SymbolicReal::phase_reduced(optimization::Policy policy) const {
    if(!policy.enabled("0025")) return *this;
    return SymbolicReal(optimization::SymbolicPhaseConstants::reduce(*this));
}
Complex SymbolicReal::cis(optimization::Policy policy) const {
    return optimization::SymbolicPhaseConstants::evaluate(*this,policy);
}
}
