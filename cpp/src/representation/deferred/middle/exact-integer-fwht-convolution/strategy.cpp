#include "representation/deferred/middle/exact-integer-fwht-convolution/strategy.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier::optimization {
using namespace tensor_detail;
IntegerConvolutionResult ExactIntegerTransform::execute(IntegerConvolutionRequest request) const {
    const auto& [left,right,active,integers,policy]=request;
    const NumericBitOperations bits(policy);
    std::map<Integer,Number> result;
    if(integers && active.size()<=12) {
        const std::size_t count=std::size_t(1)<<active.size();
        if(Integer(left.size())*right.size()>Integer(count)*(2*active.size()+1)) {
            std::vector<Integer> a(count),b(count);
            auto pack=[&](const Integer& key) {std::size_t local=0; for(std::size_t i=0;i<active.size();++i) if(bits.test(key,active[i])) local|=std::size_t(1)<<i; return local;};
            for(const auto& [key,value]:left) a[pack(key)]=std::get<Integer>(value->value());
            for(const auto& [key,value]:right) b[pack(key)]=std::get<Integer>(value->value());
            auto transform=[&](std::vector<Integer>& values) {
                for(std::size_t stride=1;stride<count;stride*=2)
                    for(std::size_t start=0;start<count;start+=2*stride) for(std::size_t i=0;i<stride;++i) {
                        const Integer low=values[start+i],high=values[start+i+stride];
                        values[start+i]=low+high; values[start+i+stride]=low-high;
                    }
            };
            transform(a); transform(b);
            for(std::size_t i=0;i<count;++i) a[i]*=b[i];
            transform(a);
            for(std::size_t i=0;i<count;++i) if(a[i]!=0) {
                Integer key=0;
                for(std::size_t j=0;j<active.size();++j) if((i>>j)&1) bits.set(key,active[j]);
                add(result,std::move(key),Number(Integer(a[i]/count)));
            }
            return result;
        }
    }
    return {};
}
}
