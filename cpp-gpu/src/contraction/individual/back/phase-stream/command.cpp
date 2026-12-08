#include "contraction/individual/back/phase-stream/command.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "contraction/deferred/middle/phase-hoist/command.hpp"
#include <cmath>
#include <cstdlib>
namespace carrier::optimization {
namespace {
Complex add(const Complex& a,const Complex& b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
Complex mul(const Complex& a,const Complex& b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
}
std::size_t PhaseStream::block_width(bool gpu_queries,std::size_t width){
    std::size_t block_width=0;
    if(gpu_queries) {
        std::size_t bound=27;
        if(const char* setting=std::getenv("CARRIER_PHASE_BLOCK_QUBITS")) {
            char* end=nullptr;const auto parsed=std::strtoul(setting,&end,10);
            if(end==setting || *end || parsed<1 || parsed>31)
                throw std::invalid_argument("CARRIER_PHASE_BLOCK_QUBITS must be between 1 and 31");
            bound=parsed;
        }
        if(width>=32 || (std::getenv("CARRIER_PHASE_BLOCK_QUBITS") && width>bound))
            block_width=std::min(width,bound);
    }
    return block_width;
}
std::vector<Number> PhaseStream::execute(const DiagonalMixerKernel& plan,const std::vector<Integer>& keys)const {
 const auto width_=plan.width_,block_width_=plan.block_width_;
 const auto& layers_=plan.layers_;const auto& input_=plan.input_;const auto& optimizations_=plan.optimizations_;
 const NumericBitOperations key_bits(optimizations_);

    const Integer low_mask=(Integer(1)<<block_width_)-1;
    std::map<Integer,Complex> terms;
    layers_[0].numeric_phase.each([&](const Integer& mask,const Real& a){terms[mask].real+=a;});
    for(const auto& [mask,a]:layers_[0].phase.angles) terms[mask].real+=a;
    for(const auto& [mask,a]:layers_[0].phase.exact_angles) terms[mask].real+=a.evaluate(optimizations_);
    for(const auto& [mask,a]:layers_[0].log_scales) terms[mask].imag+=a;
    if(!optimizations_.enabled("0125")) {
        std::vector<Complex> sums(keys.size()),errors(keys.size());
        const Integer count=Integer(1)<<width_;
        for(Integer assignment=0;assignment<count;++assignment){
            Complex angle{};
            for(const auto& [mask,value]:terms){Integer bits=mask&assignment;bool odd=false;while(bits!=0){odd=!odd;bits&=bits-1;}const Real sign=odd?-1:1;angle.real+=sign*value.real;angle.imag+=sign*value.imag;}
            const Real scale=std::exp(angle.imag);
            Complex phased{Real(scale*std::cos(angle.real)),Real(scale*std::sin(angle.real))};
            for(std::size_t q=0;q<width_;++q)phased=mul(phased,input_[q][key_bits.test(assignment,q)]);
            for(std::size_t k=0;k<keys.size();++k){
                Complex value=phased;
                for(std::size_t q=0;q<width_;++q){const auto in=key_bits.test(assignment,q),out=key_bits.test(keys[k],q);value=mul(value,layers_[0].output[q][2*out+in]);}
                const Complex adjusted{Real(value.real-errors[k].real),Real(value.imag-errors[k].imag)};
                const auto total=add(sums[k],adjusted);errors[k]={Real((total.real-sums[k].real)-adjusted.real),Real((total.imag-sums[k].imag)-adjusted.imag)};sums[k]=total;
            }
        }
        std::vector<Number> result;for(const auto& value:sums)result.emplace_back(value);return result;
    }
    std::map<Integer,std::size_t> positions;
    for(const auto& [mask,value]:terms) positions.emplace(Integer(mask&low_mask),0);
    PhaseComputeLayer layer;
    layer.output.assign(layers_[0].output.begin(),layers_[0].output.begin()+block_width_);
    for(auto& [mask,index]:positions) {
        index=layer.spectrum.size();layer.spectrum.emplace_back(mask.convert_to<std::uint32_t>(),Complex{});
    }
    const auto phase_terms=optimization::prepare_phase_terms({terms,positions,block_width_},optimizations_);
    std::vector<std::array<Complex,2>> input(input_.begin(),input_.begin()+block_width_);
    std::map<std::uint32_t,std::size_t> unique;
    std::vector<std::uint32_t> local_keys;std::vector<std::size_t> mapping;
    for(const auto& key:keys) {
        const auto low=Integer(key&low_mask).convert_to<std::uint32_t>();
        auto [it,inserted]=unique.emplace(low,local_keys.size());
        if(inserted) local_keys.push_back(low);
        mapping.push_back(it->second);
    }
    std::vector<Complex> sums(keys.size()),errors(keys.size());
    const Integer count=Integer(1)<<(width_-block_width_);
    for(Integer upper=0;upper<count;++upper) {
        phase_terms.apply(upper,layer.spectrum);
        auto block=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(local_keys),true,optimizations_);
        if(!block) throw GpuUnavailable("GPU unavailable during streamed phase contraction");
        for(std::size_t k=0;k<keys.size();++k) {
            Complex weight{1,0};
            for(std::size_t q=block_width_;q<width_;++q) {
                const auto bit=key_bits.test(upper,q-block_width_);
                const auto out=key_bits.test(keys[k],q);
                weight=mul(weight,mul(input_[q][bit],layers_[0].output[q][2*out+bit]));
            }
            const auto value=mul(weight,(*block)[mapping[k]]);
            const Complex adjusted{Real(value.real-errors[k].real),Real(value.imag-errors[k].imag)};
            const auto total=add(sums[k],adjusted);
            errors[k]={Real((total.real-sums[k].real)-adjusted.real),Real((total.imag-sums[k].imag)-adjusted.imag)};
            sums[k]=total;
        }
    }
    std::vector<Number> result;result.reserve(keys.size());
    for(const auto& value:sums) result.emplace_back(value);
    return result;
}
}
