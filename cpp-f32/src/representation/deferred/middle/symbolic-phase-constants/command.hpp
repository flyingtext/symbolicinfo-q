#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/symbolic_real.hpp"
#include "representation/deferred/middle/local-gate-and-symbolic-cache/proxy.hpp"
namespace carrier::optimization {
// Reduce exact rational periods before floating-point conversion.
class SymbolicPhaseConstants final : public StageAction<Semantic::deferred,Engine::representation> {
public:
    static SymbolicReal::Polynomial reduce(const SymbolicReal& value) {
        auto result=value.terms();
        if(auto it=result.find({1,1});it!=result.end()) {
            const Integer divisor=denominator(it->second),period=2*divisor;
            Integer remainder=numerator(it->second)%period;if(remainder<0) remainder+=period;
            it->second=Rational(remainder)/divisor;
        }
        return result;
    }
    template<class Coefficient>
    static void normalize(SymbolicReal& phase,Coefficient& coefficient,Policy policy) {
        if(!policy.enabled("0025")) return;
        phase=phase.phase_reduced();
        if(auto it=phase.terms().find({1,1});it!=phase.terms().end()) {
            const Rational quarters=it->second*4;
            const Integer whole=numerator(quarters)/denominator(quarters);
            if(whole!=0) {
                const auto n=whole.convert_to<unsigned>();
                const auto one=SymbolicReal::rational(1),half=SymbolicReal::root(2)*SymbolicReal::rational(Rational(1)/2);
                Coefficient factor;
                switch(n) {
                    case 0:factor={one,{}};break;case 1:factor={half,half};break;
                    case 2:factor={{},one};break;case 3:factor={-half,half};break;
                    case 4:factor={-one,{}};break;case 5:factor={-half,-half};break;
                    case 6:factor={{},-one};break;case 7:factor={half,-half};break;
                }
                coefficient={coefficient.real*factor.real-coefficient.imag*factor.imag,coefficient.real*factor.imag+coefficient.imag*factor.real};phase=phase-SymbolicReal::pi()*SymbolicReal::rational(Rational(whole)/4);
            }
        }
    }
    static Complex evaluate(const SymbolicReal& value,Policy policy) {
        // Numeric argument reduction is required even with eager symbolic work off:
        // converting a huge rational multiple of pi first loses its residual phase.
        const auto reduced=value.phase_reduced(Policy{});
        if(!policy.enabled("0025")) {
            const auto angle=reduced.evaluate(policy);
            return {Real(cos(angle)),Real(sin(angle))};
        }
        if(reduced.zero()) return {1,0};
        if(reduced.terms().size()==1 && reduced.terms().begin()->first==SymbolicReal::Monomial(1,1)) {
            const Rational quarters=reduced.terms().begin()->second*4;
            if(denominator(quarters)==1) {
                const Real halfroot=optimization::LocalGateConstant<Real>::get(policy.enabled("0011"),[]{return Real(1/sqrt(Real(2)));});
                const auto index=numerator(quarters).convert_to<unsigned>();
                switch(index) {
                    case 0:return {1,0};case 1:return {halfroot,halfroot};case 2:return {0,1};case 3:return {-halfroot,halfroot};
                    case 4:return {-1,0};case 5:return {-halfroot,-halfroot};case 6:return {0,-1};case 7:return {halfroot,-halfroot};
                }
            }
        }
        const auto angle=reduced.evaluate(policy);return {Real(cos(angle)),Real(sin(angle))};
    }
};
}
