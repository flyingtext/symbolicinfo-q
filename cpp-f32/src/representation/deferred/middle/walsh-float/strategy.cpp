#include "representation/deferred/middle/walsh-float/strategy.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
namespace carrier::optimization {
namespace {
void validate_size(const std::vector<Number>& values) {
    const auto count=values.size();
    if(count && (count&(count-1)))throw std::invalid_argument("Walsh butterfly size must be a power of two");
}
}
void PackedWalshButterfly::execute(std::vector<Number>& values) const {
    validate_size(values);
    bool floating=false,compatible=values.size()>=128,complex=false;
    for(const auto& value:values) {
        floating|=!value.is_integer();complex|=std::holds_alternative<Complex>(value.value());
        if(value.is_integer() && !value.is_zero()) {compatible=false;break;}
    }
    if(compatible && floating) {
        std::vector<Real> real(values.size()),imag(values.size());
        for(std::size_t i=0;i<values.size();++i) {const auto z=values[i].complex();real[i]=z.real;imag[i]=z.imag;}
        for(std::size_t stride=1;stride<values.size();stride*=2) {
            Parallel::for_each(values.size()/(2*stride),std::max(std::size_t(1),std::size_t(1024)/stride),[&](std::size_t block) {
                const auto base=block*2*stride;
                if(stride>=4) for(std::size_t i=0;i<stride;i+=4) {
                    FloatLanes::butterfly(real.data()+base+i,real.data()+base+stride+i);
                    FloatLanes::butterfly(imag.data()+base+i,imag.data()+base+stride+i);
                } else for(std::size_t i=0;i<stride;++i) {
                    const auto a=real[base+i],b=real[base+stride+i],c=imag[base+i],d=imag[base+stride+i];
                    real[base+i]=a+b;real[base+stride+i]=a-b;imag[base+i]=c+d;imag[base+stride+i]=c-d;
                }
            },policy_);
            for(std::size_t i=0;i<values.size();++i) if(!std::isfinite(real[i]) || !std::isfinite(imag[i]))
                throw std::overflow_error("non-finite packed Walsh transform");
        }
        for(std::size_t i=0;i<values.size();++i) values[i]=complex?Number(Complex{real[i],imag[i]}):Number(real[i]);
        return;
    }
    for(std::size_t stride=1;stride<values.size();stride*=2) {
        const auto pairs=values.size()/2;
        Parallel::for_each(pairs,256,[&](std::size_t index) {
            const auto base=(index/stride)*(2*stride)+index%stride;
            const Number low=values[base],high=values[base+stride];
            values[base]=low+high;values[base+stride]=low-high;
        },policy_);
    }
}
void SequentialWalshButterfly::execute(std::vector<Number>& values) const {
    validate_size(values);
    for(std::size_t stride=1;stride<values.size();stride*=2)
        for(std::size_t start=0;start<values.size();start+=2*stride)
            for(std::size_t i=0;i<stride;++i) {
                const Number low=values[start+i],high=values[start+i+stride];
                values[start+i]=low+high;values[start+i+stride]=low-high;
            }
}
SelectedWalshButterfly walsh_butterfly(const Policy& policy) {
    return SelectedWalshButterfly(policy);
}
}
