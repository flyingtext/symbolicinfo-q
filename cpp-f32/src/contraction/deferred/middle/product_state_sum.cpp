#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/middle/product-and-component-paths/strategy.hpp"
#include "representation/deferred/middle/product-sum/strategy.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
#include <boost/math/special_functions/fpclassify.hpp>
#include "carrier/representation/deferred/middle/product_state_sum.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier {
std::optional<ProductStateSum> ProductStateSum::compile(const QuantumCircuit& circuit,std::size_t max_terms,optimization::Policy policy) {
 if(has_controlled(circuit.operations()))return {};
 return optimization::component_strategy(policy).product(circuit,max_terms,policy);
}
Number ProductStateSum::amplitude(const Integer& key) const {
    const optimization::NumberProduct product(optimizations_);
    const optimization::NumericBitOperations bits(optimizations_);
    if(key<0 || (key>>qubits_)!=0) throw std::out_of_range("amplitude key outside product register");
    Number sum=0;
    for(const auto& term:terms_) {
        auto value=term.scale;
        for(std::size_t q=0;q<qubits_;++q) value=product(value,term.wires[q][bits.test(key,q)]);
        sum=sum+value;
    }
    return sum;
}
Number ProductStateSum::mass(const Integer& mask,const Integer& pattern) const {
    const optimization::NumberProduct product(optimizations_);
    const optimization::NumericBitOperations bits(optimizations_);
    if(mask<0 || pattern<0) throw std::invalid_argument("negative product subcube");
    if((pattern&mask)!=pattern || (pattern>>qubits_)!=0) return Number(0);
    // Contract the Hermitian Gram matrix by conjugate pairs. Computing both
    // triangles independently leaves an artificial imaginary residual.
    Real result=0;
    bool retry=false;
    try {
        Real sum=0, correction=0, magnitude=0;
        for(std::size_t i=0;i<terms_.size();++i) for(std::size_t j=0;j<=i;++j) {
            const auto& a=terms_[i]; const auto& b=terms_[j];
            Number value=product(a.scale,conjugate(b.scale));
            for(std::size_t q=0;q<qubits_&&!value.is_zero();++q) {
                Number local=0;
                for(std::size_t bit=0;bit<2;++bit) if(!bits.test(mask,q) || bit==bits.test(pattern,q))
                    local=local+product(a.wires[q][bit],conjugate(b.wires[q][bit]));
                value=product(value,local);
            }
            const Real term=value.complex().real*(i==j?1:2);
            const Real next=sum+term;
            // Neumaier summation also handles a new term larger than the running sum.
            if(abs(sum)>=abs(term)) correction+=Real((sum-next)+term);
            else correction+=Real((term-next)+sum);
            sum=next; magnitude+=abs(term);
        }
        result=sum+correction;
        const Real uncertainty=std::numeric_limits<Real>::epsilon()
            * Real(8+8*qubits_+4*terms_.size()*terms_.size()) * magnitude;
        retry=!boost::math::isfinite(result) || !boost::math::isfinite(magnitude)
            || result<0 || (magnitude>0 && abs(result)<=uncertainty);
    } catch(const std::domain_error&) {
        // Finite input coefficients can overflow in an intermediate Gram term
        // even when their final mass is representable.
        retry=true;
    }
    if(retry) {
        // Cancellation can destroy even the sign of a small probability. Retry
        // the stored product representation with exact rational arithmetic,
        // including small POSITIVE results, rather than clamping them to zero.
        return ExactComplex{exact_mass(mask,pattern),0}.number();
    }
    return Number(result);
}
Rational ProductStateSum::exact_mass(const Integer& mask,const Integer& pattern) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(mask<0 || pattern<0) throw std::invalid_argument("negative product subcube");
    if((pattern&mask)!=pattern || (pattern>>qubits_)!=0) return 0;
    struct ExactTerm { ExactComplex scale; std::vector<std::array<ExactComplex,2>> wires; };
    std::vector<ExactTerm> exact;
    for(const auto& term:terms_) {
        const auto scale=ExactComplex::from(term.scale);
        if(!scale) throw std::domain_error("product Born mass cancellation exceeds exact coefficient range");
        ExactTerm converted{*scale,{}};
        for(const auto& wire:term.wires) {
            const auto a=ExactComplex::from(wire[0]),b=ExactComplex::from(wire[1]);
            if(!a || !b) throw std::domain_error("product Born mass cancellation exceeds exact coefficient range");
            converted.wires.push_back({*a,*b});
        }
        exact.push_back(std::move(converted));
    }
    Rational total=0;
    for(std::size_t i=0;i<exact.size();++i) for(std::size_t j=0;j<=i;++j) {
        const auto& a=exact[i]; const auto& b=exact[j];
        auto value=a.scale*b.scale.conjugated();
        for(std::size_t q=0;q<qubits_&&!value.zero();++q) {
            ExactComplex local;
            for(std::size_t bit=0;bit<2;++bit) if(!bits.test(mask,q) || bit==bits.test(pattern,q))
                local=local+a.wires[q][bit]*b.wires[q][bit].conjugated();
            value=value*local;
        }
        total+=value.real*(i==j?1:2);
    }
    if(total<0) throw std::logic_error("negative exact product Born mass");
    return total;
}
std::array<Real,2> ProductStateSum::exact_conditional_split(const Integer& mask,const Integer& pattern,std::size_t bit) const {
    if(bit>=qubits_) throw std::out_of_range("split bit outside product register");
    const Integer flag=Integer(1)<<bit;
    if((mask&flag)!=0) {
        const auto total=exact_mass(mask,pattern);
        if(total==0) return {0,0};
        return (pattern&flag)==0?std::array<Real,2>{1,0}:std::array<Real,2>{0,1};
    }
    const Rational left=exact_mass(mask|flag,pattern),right=exact_mass(mask|flag,pattern|flag);
    const Rational total=left+right;
    if(total==0) return {0,0};
    // Divide BEFORE conversion: a valid conditional probability can survive
    // even when the absolute prefix mass is below Real's exponent range.
    return {decimal_value(left/total),decimal_value(right/total)};
}

}
