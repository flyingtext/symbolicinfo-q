#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/contraction/distribution/back/phase_bound_plan.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"

namespace carrier {
namespace {
// Outward rounding bounds optional certificate storage, not simulation precision.
Rational upward(const Rational& value) {
    const Integer scale=Integer(1)<<128;
    const Integer scaled=numerator(value)*scale, divisor=denominator(value);
    return Rational(Integer((scaled+divisor-1)/divisor))/scale;
}
std::optional<ExactComplex> exact(const Complex& value) {return ExactComplex::from(Number(value));}
}
std::shared_ptr<const PhaseBoundPlan> PhaseBoundPlan::compile_impl(const PhaseTracePlan& source) {
    std::call_once(source.phase_once_,[&]{source.rotations_=source.phases_.trigonometric_terms(source.optimizations_);});
    std::vector<std::array<ExactComplex,2>> input;
    for(const auto& wire:source.input_) {
        const auto a=exact(wire[0]),b=exact(wire[1]);if(!a || !b)return {};
        input.push_back({*a,*b});
    }
    Rational residual=0;
    for(const auto& [mask,rotation]:source.rotations_) {
        if(mask==0)continue; // A common scalar cancels from conditional ratios.
        const auto value=exact(rotation);if(!value)return {};
        if((mask&(mask-1))==0) {
            const auto q=boost::multiprecision::lsb(mask);
            input[q][0]=input[q][0]*(*value);
            input[q][1]=input[q][1]*value->conjugated();
            continue;
        }
        const bool pauli=abs(value->imag)>abs(value->real);
        const Rational leading=pauli?value->imag:value->real;
        if(leading==0)return {};
        if(pauli) {
            Integer rest=mask;
            while(rest!=0) {
                const auto q=boost::multiprecision::lsb(rest);rest&=rest-1;
                input[q][1]=ExactComplex{}-input[q][1];
            }
        }
        // Divide out the dominant scalar/Pauli term: V = I +/- i*t*Z_mask.
        // ||V|| = sqrt(1+t^2), so ||V W - I|| <= ||V||*||W-I|| + |t|.
        // All omitted rotations commute with the retained local phases.
        const Rational t=abs((pauli?value->real:value->imag)/leading);
        residual=upward(sqrt_upper(Rational(1)+t*t)*residual+t);
        // This monotone certificate can no longer give a positive event lower
        // bound. Decline once, rather than paying this cost at every prefix.
        if(residual>=1)return {};
    }
    auto result=std::make_shared<PhaseBoundPlan>();
    result->optimizations_=source.optimizations_;
    Rational input_norm=1,output_norm=1;
    for(std::size_t q=0;q<input.size();++q) {
        std::array<ExactComplex,4> matrix;
        for(std::size_t i=0;i<4;++i) {
            const auto value=exact(source.output_[q][i]);if(!value)return {};
            matrix[i]=*value;
        }
        const auto a=matrix[0]*input[q][0]+matrix[1]*input[q][1];
        const auto b=matrix[2]*input[q][0]+matrix[3]*input[q][1];
        result->weights_.push_back({a.norm(),b.norm()});
        input_norm=upward(input_norm*sqrt_upper(input[q][0].norm()+input[q][1].norm()));
        // Gershgorin bound on the 2x2 Gram matrix also accounts for rounding
        // in the stored output gates; exact unitarity is not assumed here.
        const Rational g0=matrix[0].norm()+matrix[2].norm(),g1=matrix[1].norm()+matrix[3].norm();
        const auto off=matrix[0].conjugated()*matrix[1]+matrix[2].conjugated()*matrix[3];
        output_norm=upward(output_norm*sqrt_upper(std::max(g0,g1)+sqrt_upper(off.norm())));
    }
    result->error_=upward(residual*input_norm*output_norm);
    return result;
}
std::array<Rational,2> PhaseBoundPlan::mass_bounds(const Integer& mask,const Integer& pattern) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(mask<0 || pattern<0 || (pattern&mask)!=pattern || (mask>>weights_.size())!=0)
        throw std::invalid_argument("invalid phase bound assignment");
    Rational mass=1;
    for(std::size_t q=0;q<weights_.size();++q)
        mass*=bits.test(mask,q)?weights_[q][bits.test(pattern,q)]:weights_[q][0]+weights_[q][1];
    const Rational root_hi=sqrt_upper(mass),root_lo=root_hi==0?Rational(0):Rational(mass/root_hi);
    const Rational lo=root_lo>error_?Rational(root_lo-error_):Rational(0),hi=root_hi+error_;
    return {lo*lo,hi*hi};
}
}
