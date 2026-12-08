#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#include "carrier/contraction/deferred/back/classified-kernel/strategy.hpp"
#include "carrier/contraction/deferred/back/arity-kernel/strategy.hpp"
#include "contraction/deferred/back/dense-address-cache/proxy.hpp"
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include <bit>
#include "carrier/common/numeric/float_lanes.hpp"
#include <deque>
#include <mutex>
namespace carrier {
std::shared_ptr<const DenseKernel> DenseKernel::compile(const Scopes& inputs,const Integer& eliminated,std::size_t max_axes,optimization::Policy policy) {
    if(inputs.empty() || inputs.size()>256) return {};
    std::vector<Integer> scope;
    for(const auto& input:inputs) {
        if(!std::is_sorted(input.begin(),input.end()) || std::adjacent_find(input.begin(),input.end())!=input.end()) return {};
        scope=tensor_detail::joined(scope,input);
    }
    if(scope.empty() || scope.size()>std::min(max_axes,std::size_t(16))) return {};
    const auto found=std::lower_bound(scope.begin(),scope.end(),eliminated);
    if(found==scope.end() || *found!=eliminated) return {};
    const auto dimension=std::size_t(1)<<scope.size();
    if(dimension*inputs.size()>65536) return {};
    return optimization::address_plan({inputs,eliminated,max_axes,policy,[&]() -> std::shared_ptr<const DenseKernel> {
    auto result=std::make_shared<DenseKernel>();result->dimension_=dimension;result->axis_=found-scope.begin();
    std::vector<std::vector<std::size_t>> positions;
    for(const auto& input:inputs) {
        result->sizes_.push_back(std::size_t(1)<<input.size());
        std::vector<std::size_t> row;for(const auto& variable:input)row.push_back(std::lower_bound(scope.begin(),scope.end(),variable)-scope.begin());
        positions.push_back(std::move(row));
    }
    result->projection_=optimization::projection_strategy(policy).execute({scope.size(),positions,1});
    scope.erase(found);result->output_=std::move(scope);
    return result;
    }});
}
std::size_t DenseKernel::units() const {return projection_.units()+sizes_.size()+output_.size();}
std::array<std::size_t,2> DenseKernel::source_pair(std::size_t output) const {
    if(sizes_.size()!=1 || output>=output_size()) throw std::out_of_range("invalid unary dense projection");
    const auto mask=(std::size_t(1)<<axis_)-1;
    const auto key=(output&mask)|((output&~mask)<<1);
    return {projection_.at(0,key),projection_.at(0,key+(std::size_t(1)<<axis_))};
}
Number DenseKernel::cell(std::span<const std::span<const Number>> inputs,std::size_t output,optimization::Policy policy) const {
    const optimization::NumberProduct product(policy);
    if(output>=output_size() || inputs.size()!=sizes_.size()) throw std::out_of_range("invalid dense cell");
    for(std::size_t i=0;i<inputs.size();++i) if(inputs[i].size()!=sizes_[i]) throw std::invalid_argument("dense cell input mismatch");
    const auto mask=(std::size_t(1)<<axis_)-1;
    const auto key=(output&mask)|((output&~mask)<<1);
    Number low=1,high=1;
    for(std::size_t i=0;i<inputs.size();++i) {
        if(!low.is_zero()) low=product(low,inputs[i][projection_.at(i,key)]);
        if(!high.is_zero()) high=product(high,inputs[i][projection_.at(i,key+(std::size_t(1)<<axis_))]);
    }
    return low+high;
}
std::optional<TensorFacts> DenseKernel::packed(std::span<const std::span<const Number>> inputs,std::span<Number> output,bool fused,optimization::Policy policy) const {
    const optimization::OutputFacts collector(fused);
    const bool cache_isa=policy.enabled("0055");
    if(output.size()<128) return {};
    bool complex=false,floating=false;
    for(const auto& input:inputs) for(const auto& value:input) {
        if(value.is_integer()) {const auto& n=std::get<Integer>(value.value());if(n < -1 || n > 1) return {};}
        else floating=true;
        complex|=std::holds_alternative<Complex>(value.value());
    }
    if(!floating) return {};
    std::vector<std::vector<Complex>> values(inputs.size());
    for(std::size_t i=0;i<inputs.size();++i) {
        values[i].reserve(inputs[i].size());for(const auto& value:inputs[i]) values[i].push_back(value.complex());
    }
    const auto mask=(std::size_t(1)<<axis_)-1;
    std::vector<TensorFacts> facts((output.size()+127)/128);
    Parallel::for_each(facts.size(),2,[&](std::size_t tile) {
        for(std::size_t start=tile*128;start<std::min(output.size(),(tile+1)*128);start+=4) {
            FloatLanes low,high;low.real.fill(1);high.real.fill(1);
            for(std::size_t input=0;input<inputs.size();++input) {
                FloatLanes a,b;
                for(std::size_t lane=0;lane<4;++lane) {
                    const auto out=start+lane,key=(out&mask)|((out&~mask)<<1);
                    const auto x=values[input][projection_.at(input,key)];
                    const auto y=values[input][projection_.at(input,key+(std::size_t(1)<<axis_))];
                    a.real[lane]=x.real;a.imag[lane]=x.imag;b.real[lane]=y.real;b.imag[lane]=y.imag;
                }
                low=FloatLanes::multiply(low,a,cache_isa);high=FloatLanes::multiply(high,b,cache_isa);
            }
            for(std::size_t lane=0;lane<4;++lane) {
                const auto out=start+lane,key=(out&mask)|((out&~mask)<<1);
                bool exact=true;
                for(std::size_t input=0;input<inputs.size();++input)
                    exact &= inputs[input][projection_.at(input,key)].is_integer() &&
                        inputs[input][projection_.at(input,key+(std::size_t(1)<<axis_))].is_integer();
                if(exact) output[out]=cell(inputs,out);
                else output[out]=complex?Number(Complex{low.real[lane]+high.real[lane],low.imag[lane]+high.imag[lane]}):Number(Real(low.real[lane]+high.real[lane]));
                collector.write(facts[tile],output[out]);
            }
        }
    },policy);
    for(std::size_t t=0;t<facts.size();++t)collector.finish(facts[t],output.subspan(t*128,std::min(std::size_t(128),output.size()-t*128)));
    TensorFacts summary;for(const auto& fact:facts) summary.merge(fact);return summary;
}
TensorFacts DenseKernel::execute(std::span<const std::span<const Number>> inputs,std::span<Number> output,std::span<const TensorFacts> facts,optimization::Policy policy) const {
    if(!facts.empty() && facts.size()!=inputs.size()) throw std::invalid_argument("dense facts shape mismatch");
    if(inputs.size()!=sizes_.size() || output.size()!=output_size()) throw std::invalid_argument("dense kernel shape mismatch");
    for(std::size_t i=0;i<inputs.size();++i) if(inputs[i].size()!=sizes_[i]) throw std::invalid_argument("dense input size mismatch");
    if(auto result=packed(inputs,output,policy.enabled("0161"),policy)) return *result;
    if(!optimization::classification(policy).execute(!facts.empty()))facts={};
    return optimization::dispatch_arity(inputs.size(),policy,[&]<std::size_t Arity>() {return run<Arity>(inputs,output,facts,policy.enabled("0161"),policy);});
}
}
