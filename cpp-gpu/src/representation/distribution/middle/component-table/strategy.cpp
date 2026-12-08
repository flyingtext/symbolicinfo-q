#include "representation/distribution/middle/component-table/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
namespace carrier {
std::shared_ptr<const DecisionSamplingTable> DecisionSamplingTable::compile_components(
    const std::vector<std::pair<Factor,std::vector<std::size_t>>>& components,std::size_t qubits,const optimization::Policy& policy) {
    const optimization::NumericBitOperations key_bits(policy);
    auto result=std::make_shared<DecisionSamplingTable>();
    result->optimizations_=policy;
    result->owners_.resize(qubits);std::vector<bool> seen(qubits);
    for(const auto& [factor,bits]:components) {
        if(bits.size()>10 || factor.variables.size()!=bits.size()) return {};
        const auto dimension=std::size_t(1)<<bits.size();
        std::vector<Real> weights(dimension*2);
        // Positive common binary scaling prevents intermediate mass underflow.
        int exponent=std::numeric_limits<int>::min();
        for(const auto& [key,value]:factor.entries) {
            if(key<0 || (key>>bits.size())!=0) return {};
            if(value.is_integer()) {
                if(std::get<Integer>(value.value())<0) return {};
            } else {
                const auto z=value.complex();if(z.imag!=0 || z.real<0) return {};
            }
            exponent=std::max(exponent,BinaryScale::exponent(value));
        }
        if(exponent==std::numeric_limits<int>::min()) return {};
        for(const auto& [key,value]:factor.entries) {
            std::size_t reversed=0;
            for(std::size_t i=0;i<bits.size();++i) reversed=(reversed<<1)|key_bits.test(key,i);
            const auto scaled=BinaryScale::apply(value,exponent).complex().real;
            if(!value.is_zero() && scaled==0) return {};
            weights[dimension+reversed]=scaled;
        }
        for(std::size_t i=dimension;i-->1;) weights[i]=weights[i*2]+weights[i*2+1];
        const auto offset=result->probabilities_.size();
        result->probabilities_.resize(offset+dimension);result->flags_.resize(offset+dimension);
        for(std::size_t i=1;i<dimension;++i) {
            const auto& low=weights[i*2];const auto& high=weights[i*2+1];
            if(weights[i]==0) continue;
            const Real p=low/weights[i];
            // Do not silently turn a live rare edge into a deterministic branch.
            if((low!=0 && p==0) || (high!=0 && p==1)) return {};
            result->probabilities_[offset+i]=p;
            result->flags_[offset+i]=(low!=0?1:0)|(high!=0?2:0);
        }
        for(std::size_t i=0;i<bits.size();++i) {
            if(bits[i]>=qubits || seen[bits[i]] || (i && bits[i-1]<=bits[i])) return {};
            seen[bits[i]]=true;result->owners_[bits[i]]={result->components_.size(),i};
        }
        result->components_.push_back({bits,offset});
    }
    if(std::find(seen.begin(),seen.end(),false)!=seen.end()) return {};
    return result;
}
std::shared_ptr<const DecisionSamplingTable> DecisionSamplingTable::compile_train(const TensorTrain& train,const optimization::Policy& policy) {
    try {
    const auto& cores=train.cores();
    if(cores.size()>65536) return {};
    std::size_t total_cells=0;
    std::vector<std::pair<Factor,std::vector<std::size_t>>> components;
    for(std::size_t start=0;start<cores.size();) {
        std::size_t end=start;
        do {++end;if(end-start>10) return {};} while(end<cores.size() && TensorTrain::right(cores[end-1])!=1);
        if(TensorTrain::left(cores[start])!=1 || TensorTrain::right(cores[end-1])!=1) return {};
        TensorTrain component(std::vector<TensorTrain::Core>(cores.begin()+start,cores.begin()+end));
        if(component.stored_entries()>16384) return {};
        const auto width=end-start,dimension=std::size_t(1)<<width;
        total_cells+=dimension;if(total_cells>16384) return {};
        std::vector<Number> amplitudes;amplitudes.reserve(dimension);int exponent=std::numeric_limits<int>::min();
        for(std::size_t key=0;key<dimension;++key) {
            amplitudes.push_back(component.amplitude(Integer(key),policy));
            exponent=std::max(exponent,BinaryScale::exponent(amplitudes.back()));
        }
        if(exponent==std::numeric_limits<int>::min()) return {};
        Factor weights;std::vector<std::size_t> bits;
        for(std::size_t i=0;i<width;++i) {weights.variables.emplace_back(i);bits.push_back(end-i-1);}
        for(std::size_t key=0;key<dimension;++key) {
            const auto z=BinaryScale::apply(amplitudes[key],exponent).complex();const Real mass=z.real*z.real+z.imag*z.imag;
            if(!amplitudes[key].is_zero() && mass==0) return {};
            if(mass==0) continue;
            std::size_t reversed=0;for(std::size_t i=0;i<width;++i) reversed=(reversed<<1)|((key>>i)&1);
            weights.entries.emplace(Integer(reversed),Number(mass));
        }
        components.emplace_back(std::move(weights),std::move(bits));start=end;
    }
    return compile_components(components,cores.size(),policy);
    } catch(const std::domain_error&) {return {};}
      catch(const std::overflow_error&) {return {};}
}

}
namespace carrier::optimization {
std::shared_ptr<const DecisionSamplingTable> PreparedComponents::execute(ComponentTableRequest r) const {
    return r.train?DecisionSamplingTable::compile_train(*r.train,r.policy):DecisionSamplingTable::compile_components(*r.components,r.qubits,r.policy);
}
}
