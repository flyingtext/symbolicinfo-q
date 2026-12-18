#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "contraction/distribution/back/scalar_product.hpp"
#include "representation/distribution/middle/born-dag/strategy.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include <set>
#include "carrier/common/numeric/binary_scale.hpp"
namespace carrier {
std::optional<DecisionMassPlan> DecisionMassPlan::compile(const std::vector<AdaptiveFactor>& factors,const std::vector<Integer>& outputs,std::size_t budget,optimization::Policy policy) {
    return optimization::born_dag(policy).execute({factors,outputs,budget,policy});
}
Number DecisionMassPlan::mass(const Integer& mask,const Integer& pattern) const {
    const optimization::NumberProduct product(optimizations_);
    const optimization::NumericBitOperations bits(optimizations_);
    if(mask<0 || pattern<0) throw std::invalid_argument("negative assignment");
    if((pattern&mask)!=pattern || (pattern>>qubits_)!=0) return 0;
    detail::ScalarProduct result;
    for(const auto& component:components_) {
        Integer local_mask=0,local_pattern=0;
        for(std::size_t i=0;i<component.bits.size();++i) {
            if(bits.test(mask,component.bits[i])) bits.set(local_mask,i);
            if(bits.test(pattern,component.bits[i])) bits.set(local_pattern,i);
        }
        result.multiply(component.factor.contract(local_mask,local_pattern,optimizations_),product);
    }
    return result.absolute();
}
std::array<Number,2> DecisionMassPlan::conditional_split(const Integer& mask,const Integer& pattern,std::size_t bit) const {
    const optimization::NumberProduct product(optimizations_);
    const optimization::NumericBitOperations bits(optimizations_);
    if(bit>=qubits_) throw std::out_of_range("split bit outside register");
    if(mask<0 || pattern<0) throw std::invalid_argument("negative assignment");
    if((pattern&mask)!=pattern || (pattern>>qubits_)!=0) return {0,0};
    std::array<Number,2> result{1,1};
    for(const auto& component:components_) {
        Integer local_mask=0,local_pattern=0;std::optional<std::size_t> target;
        for(std::size_t i=0;i<component.bits.size();++i) {
            if(bits.test(mask,component.bits[i])) bits.set(local_mask,i);
            if(bits.test(pattern,component.bits[i])) bits.set(local_pattern,i);
            if(component.bits[i]==bit) target=i;
        }
        if(target) {
            const Integer flag=Integer(1)<<*target;
            for(std::size_t value=0;value<2;++value) {
                if((local_mask&flag)!=0 && bits.test(local_pattern,*target)!=bool(value)) result[value]=0;
                else result[value]=product(result[value],component.factor.contract(local_mask|flag,value?Integer(local_pattern|flag):Integer(local_pattern&~flag),optimizations_));
            }
        } else {
            const auto weight=component.factor.contract(local_mask,local_pattern,optimizations_);
            if(weight.is_zero()) return {0,0};
            const auto z=weight.complex();if(z.real>0 && z.imag==0) continue;
            for(auto& value:result) value=product(value,weight);
        }
        const auto exponent=std::max(BinaryScale::exponent(result[0]),BinaryScale::exponent(result[1]));
        if(exponent==std::numeric_limits<int>::min()) return {0,0};
        for(auto& value:result) value=BinaryScale::apply(value,exponent);
    }
    return result;
}
std::size_t DecisionMassPlan::nodes() const {
    std::size_t result=0;for(const auto& component:components_) result+=component.factor.units();return result;
}
}
