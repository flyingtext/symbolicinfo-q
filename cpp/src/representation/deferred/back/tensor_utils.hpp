#pragma once
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
#include <algorithm>
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
namespace carrier::tensor_detail {
inline bool bit(const Integer& key,std::size_t position,const optimization::NumericBitOperations& bits) { return bits.test(key,position); }
inline bool parity(Integer key) { bool odd=false; while(key!=0) { odd=!odd; key &= key-1; } return odd; }
inline void add(std::map<Integer,Number>& values,Integer key,const Number& value) {
    if(value.is_zero()) return;
    auto it=values.find(key);
    if(it==values.end()) values.emplace(std::move(key),value);
    else { it->second=it->second+value; if(it->second.is_zero()) values.erase(it); }
}
inline std::vector<Integer> canonical(std::vector<Integer> scope) {
    std::sort(scope.begin(),scope.end());
    if((!scope.empty() && scope.front()<0) || std::adjacent_find(scope.begin(),scope.end())!=scope.end())
        throw std::invalid_argument("invalid tensor scope");
    return scope;
}
inline Integer embed(const Integer& mask,const std::vector<Integer>& from,const std::vector<Integer>& to,const optimization::NumericBitOperations& bits) {
    if(mask<0 || (mask>>from.size())!=0) throw std::invalid_argument("assignment outside tensor scope");
    if(from==to) return mask;
    Integer result=0;
    for(std::size_t i=0;i<from.size();++i) if(bit(mask,i,bits)) {
        auto it=std::lower_bound(to.begin(),to.end(),from[i]);
        if(it==to.end() || *it!=from[i]) throw std::logic_error("missing tensor variable");
        bits.set(result,static_cast<std::size_t>(it-to.begin()));
    }
    return result;
}
inline std::vector<Integer> joined(const std::vector<Integer>& a,const std::vector<Integer>& b) {
    std::vector<Integer> result;
    std::set_union(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(result)); return result;
}
inline Integer erase_bit(const Integer& key,std::size_t position) {
    return (key & ((Integer(1)<<position)-1)) | ((key>>(position+1))<<position);
}
inline Factor canonical_factor(const Factor& f,const optimization::NumericBitOperations& bits) {
    if(f.spectrum) throw std::invalid_argument("expected sparse values");
    Factor result{canonical(f.variables),{}};
    for(const auto& [key,value]:f.entries) add(result.entries,embed(key,f.variables,result.variables,bits),value);
    return result;
}
inline void spend(std::size_t& remaining,std::size_t amount=1) {
    if(amount>remaining) throw ConversionLimit();
    remaining-=amount;
}
} // namespace carrier::tensor_detail
