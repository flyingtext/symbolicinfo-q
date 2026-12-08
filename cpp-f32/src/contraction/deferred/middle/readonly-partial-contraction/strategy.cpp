#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/middle/readonly-partial-contraction/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier {
using namespace tensor_detail;
Number AdaptiveFactor::contract_impl(const Integer& mask,const Integer& pattern,const optimization::Policy& policy) const {
    const optimization::NumberProduct product(policy);
    const optimization::NumericBitOperations bits(policy);
    if(mask<0 || pattern<0 || (mask>>variables().size())!=0 || (pattern&mask)!=pattern)
        throw std::invalid_argument("invalid factor contraction assignment");
    if(const auto* factor=std::get_if<Factor>(value_.get())) {
        Number result;
        for(const auto& [key,value]:factor->entries) if((key&mask)==pattern) result=result+value;
        return result;
    }
    if(const auto* walsh=std::get_if<WalshSpectrum>(value_.get())) {
        Number result; std::size_t free=0;
        for(std::size_t i=0;i<variables().size();++i) free+=!bits.test(mask,i);
        for(const auto& [key,value]:walsh->coefficients()) if((key&mask)==key)
            result=result+(parity(Integer(key&pattern))?-value:value);
        return product(result,Number(Integer(1)<<free));
    }
    return std::get<DecisionDiagram>(*value_).contract(mask,pattern);
}
AdaptiveFactor AdaptiveFactor::conditioned_impl(const Integer& variable,bool value,const optimization::Policy& policy) const {
    const optimization::NumericBitOperations bits(policy);
    auto scope=variables(); auto it=std::lower_bound(scope.begin(),scope.end(),variable);
    if(it==scope.end() || *it!=variable) return with_optimizations(policy);
    const auto position=static_cast<std::size_t>(it-scope.begin()); scope.erase(it);
    if(const auto* f=std::get_if<Factor>(value_.get())) {
        Factor result{scope,{}};
        for(const auto& [key,c]:f->entries) if(bits.test(key,position)==value) add(result.entries,erase_bit(key,position),c);
        return AdaptiveFactor(result,policy);
    }
    if(const auto* w=std::get_if<WalshSpectrum>(value_.get())) {
        std::map<Integer,Number> coefficients;
        for(const auto& [key,c]:w->coefficients()) add(coefficients,erase_bit(key,position),bits.test(key,position)&&value?-c:c);
        return AdaptiveFactor(WalshSpectrum(std::move(scope),std::move(coefficients),policy),policy);
    }
    return AdaptiveFactor(std::get<DecisionDiagram>(*value_).with_optimizations(policy).conditioned(variable,value));
}
AdaptiveFactor AdaptiveFactor::summed_impl(const Integer& variable,const RepresentationPolicy& policy) const {
    auto scope=variables(); auto it=std::lower_bound(scope.begin(),scope.end(),variable);
    if(it==scope.end() || *it!=variable) throw std::invalid_argument("variable outside factor scope");
    auto position=static_cast<std::size_t>(it-scope.begin()); scope.erase(it);
    if(const auto* f=std::get_if<Factor>(value_.get())) {
        Factor result{scope,{}};
        for(const auto& [key,c]:f->entries) add(result.entries,erase_bit(key,position),c);
        return AdaptiveFactor(result,policy.optimizations).optimized(policy);
    }
    if(const auto* w=std::get_if<WalshSpectrum>(value_.get())) return AdaptiveFactor(w->summed(variable,policy.optimizations),policy.optimizations).optimized(policy);
    return AdaptiveFactor(std::get<DecisionDiagram>(*value_).with_optimizations(policy.optimizations).summed(variable)).optimized(policy);
}
}

namespace carrier::optimization {
Number CompressedPartialContraction::contract(const AdaptiveFactor& source,const Integer& mask,const Integer& pattern,const Policy& policy) const {return source.contract_impl(mask,pattern,policy);}
AdaptiveFactor CompressedPartialContraction::conditioned(const AdaptiveFactor& source,const Integer& variable,bool value,const Policy& policy) const {return source.conditioned_impl(variable,value,policy);}
AdaptiveFactor CompressedPartialContraction::summed(const AdaptiveFactor& source,const Integer& variable,const RepresentationPolicy& policy) const {return source.summed_impl(variable,policy);}
Number EnumeratedPartialContraction::contract(const AdaptiveFactor& source,const Integer& mask,const Integer& pattern,const Policy&) const {
    if(mask<0 || pattern<0 || (mask>>source.variables().size())!=0 || (pattern&mask)!=pattern)
        throw std::invalid_argument("invalid factor contraction assignment");
    Number result;
    const Integer end=Integer(1)<<source.variables().size();
    for(Integer key=0;key<end;++key) if((key&mask)==pattern) result=result+source.at(key);
    return result;
}
namespace {
Integer insert_axis(const Integer& key,std::size_t axis,bool value) {
    const Integer low=(Integer(1)<<axis)-1;
    return (key&low)|((key>>axis)<<(axis+1))|(Integer(value)<<axis);
}
}
AdaptiveFactor EnumeratedPartialContraction::conditioned(const AdaptiveFactor& source,const Integer& variable,bool value,const Policy& policy) const {
    auto scope=source.variables();const auto it=std::lower_bound(scope.begin(),scope.end(),variable);
    if(it==scope.end() || *it!=variable)return source.with_optimizations(policy);
    const auto axis=std::size_t(it-scope.begin());scope.erase(it);
    Factor result{scope,{}};const Integer end=Integer(1)<<scope.size();
    for(Integer key=0;key<end;++key) {auto entry=source.at(insert_axis(key,axis,value));if(!entry.is_zero())result.entries.emplace(key,std::move(entry));}
    return AdaptiveFactor(result,policy);
}
AdaptiveFactor EnumeratedPartialContraction::summed(const AdaptiveFactor& source,const Integer& variable,const RepresentationPolicy& policy) const {
    auto scope=source.variables();const auto it=std::lower_bound(scope.begin(),scope.end(),variable);
    if(it==scope.end() || *it!=variable)throw std::invalid_argument("variable outside factor scope");
    const auto axis=std::size_t(it-scope.begin());scope.erase(it);
    Factor result{scope,{}};const Integer end=Integer(1)<<scope.size();
    for(Integer key=0;key<end;++key) {auto entry=source.at(insert_axis(key,axis,false))+source.at(insert_axis(key,axis,true));if(!entry.is_zero())result.entries.emplace(key,std::move(entry));}
    return AdaptiveFactor(result,policy.optimizations).optimized(policy);
}
const PartialContraction& partial_contraction(const Policy& policy) {
    static const CompressedPartialContraction compressed;
    static const EnumeratedPartialContraction enumerated;
    return policy.enabled("0001")?static_cast<const PartialContraction&>(compressed):enumerated;
}
}
