#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "representation/deferred/middle/walsh-sorted-runs/strategy.hpp"
#include "representation/deferred/middle/exact-integer-fwht-convolution/strategy.hpp"
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "representation/deferred/middle/walsh-float/strategy.hpp"
namespace carrier {
using namespace tensor_detail;

WalshSpectrum::WalshSpectrum(std::vector<Integer> scope,std::map<Integer,Number> coefficients,optimization::Policy policy)
    : variables_(canonical(scope)) {
    const optimization::NumericBitOperations bits(policy);
    for(const auto& [mask,value]:coefficients) add(coefficients_,embed(mask,scope,variables_,bits),value);
}
Number WalshSpectrum::at(const Integer& assignment) const {
    if(assignment<0 || (assignment>>variables_.size())!=0) throw std::out_of_range("Walsh assignment outside scope");
    Number value;
    for(const auto& [mask,c]:coefficients_) value=value+(parity(Integer(mask&assignment)) ? -c : c);
    return value;
}
WalshSpectrum WalshSpectrum::from_sparse(const Factor& input,std::size_t limit,optimization::Policy policy) {
    const optimization::NumericBitOperations bits(policy);
    auto source=canonical_factor(input,bits);
    const Integer dimension=Integer(1)<<source.variables.size();
    const bool dense=source.variables.size()<=16 && source.entries.size()>source.variables.size()+1;
    const Integer work=dimension*Integer(dense?source.variables.size()+1:source.entries.size()+1);
    if(work>limit) throw ConversionLimit();
    std::map<Integer,Number> coefficients;
    std::vector<Number> values(detail::index(dimension));
    if(dense) {
        for(const auto& [key,value]:source.entries) values[detail::index(key)]=value;
        optimization::walsh_butterfly(policy).execute(values);
        for(auto& value:values) value=value/Number(dimension);
    } else Parallel::for_each(values.size(),std::max(std::size_t(1),std::size_t(4096)/(source.entries.size()+1)),[&](std::size_t i) {
        Number value; const Integer mask=i;
        for(const auto& [key,c]:source.entries) value=value+(parity(Integer(key&mask)) ? -c : c);
        values[i]=value/Number(dimension);
    },policy);
    for (std::size_t i=0;i<values.size();++i) add(coefficients,Integer(i),values[i]);
    return WalshSpectrum(source.variables,std::move(coefficients),policy);
}
WalshSpectrum WalshSpectrum::multiplied(const WalshSpectrum& other,optimization::Policy policy) const {
    const optimization::NumericBitOperations bits(policy);
    const optimization::NumberProduct product(policy);
    auto scope=joined(variables_,other.variables_);
    std::map<Integer,Number> result;
    std::vector<std::pair<Integer,const Number*>> left,right;
    Integer support=0; bool integers=true;
    for(const auto& [key,value]:coefficients_) { auto k=embed(key,variables_,scope,bits); support|=k; left.emplace_back(std::move(k),&value); integers&=value.is_integer(); }
    for(const auto& [key,value]:other.coefficients_) { auto k=embed(key,other.variables_,scope,bits); support|=k; right.emplace_back(std::move(k),&value); integers&=value.is_integer(); }
    std::vector<std::size_t> active;
    for(std::size_t i=0;i<scope.size();++i) if(bit(support,i,bits)) active.push_back(i);
    if(auto transformed=optimization::integer_convolution({left,right,active,integers},policy))
        return WalshSpectrum(std::move(scope),std::move(*transformed),policy);
    if(!integers && active.size()<=12) {
        const auto count=std::size_t(1)<<active.size();
        if(Integer(left.size())*right.size()>Integer(count)*(2*active.size()+1)) {
            std::vector<Number> a(count),b(count);
            auto pack=[&](const Integer& key) {std::size_t local=0;for(std::size_t i=0;i<active.size();++i) if(bit(key,active[i],bits)) local|=std::size_t(1)<<i;return local;};
            for(const auto& [key,value]:left) a[pack(key)]=*value;
            for(const auto& [key,value]:right) b[pack(key)]=*value;
            optimization::walsh_butterfly(policy).execute(a);optimization::walsh_butterfly(policy).execute(b);
            Parallel::for_each(count,256,[&](std::size_t i){a[i]=product(a[i],b[i]);},policy);
            optimization::walsh_butterfly(policy).execute(a);
            for(std::size_t i=0;i<count;++i) if(!a[i].is_zero()) {
                Integer key=0;for(std::size_t j=0;j<active.size();++j) if((i>>j)&1) bits.set(key,active[j]);
                add(result,std::move(key),a[i]/Number(count));
            }
            return WalshSpectrum(std::move(scope),std::move(result),policy);
        }
    }
    result=optimization::sparse_product(policy).execute({left,right});
    return WalshSpectrum(std::move(scope),std::move(result),policy);
}
WalshSpectrum WalshSpectrum::summed(const Integer& variable,optimization::Policy policy) const {
    const optimization::NumericBitOperations bits(policy);
    const optimization::NumberProduct product(policy);
    auto it=std::lower_bound(variables_.begin(),variables_.end(),variable);
    if(it==variables_.end() || *it!=variable) throw std::invalid_argument("variable outside Walsh scope");
    auto position=static_cast<std::size_t>(it-variables_.begin());
    auto scope=variables_; scope.erase(scope.begin()+position);
    std::map<Integer,Number> result;
    for(const auto& [mask,c]:coefficients_) if(!bit(mask,position,bits)) add(result,erase_bit(mask,position),product(Number(2),c));
    return WalshSpectrum(std::move(scope),std::move(result),policy);
}
Factor WalshSpectrum::sparse(std::size_t limit,optimization::Policy policy) const {
    const Integer dimension=Integer(1)<<variables_.size();
    const bool dense=variables_.size()<=16 && coefficients_.size()>variables_.size()+1;
    if(dimension*Integer(dense?variables_.size()+1:coefficients_.size()+1)>limit) throw ConversionLimit();
    Factor result{variables_,{}};
    std::vector<Number> values(detail::index(dimension));
    if(dense) {
        for(const auto& [key,value]:coefficients_) values[detail::index(key)]=value;
        optimization::walsh_butterfly(policy).execute(values);
    } else Parallel::for_each(values.size(),std::max(std::size_t(1),std::size_t(4096)/(coefficients_.size()+1)),
        [&](std::size_t i){values[i]=at(Integer(i));},policy);
    for (std::size_t i=0;i<values.size();++i) add(result.entries,Integer(i),values[i]);
    return result;
}
} // namespace carrier
