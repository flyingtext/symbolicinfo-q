#include "representation/distribution/middle/component-table/strategy.hpp"
#include "representation/deferred/middle/tensor-train-initial-state/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
namespace carrier {
std::shared_ptr<const DecisionSamplingTable> DecisionSamplingTable::from_masses(const std::vector<Real>& masses,optimization::Policy policy) {
    if(masses.size()<4 || (masses.size()&(masses.size()-1))!=0) return {};
    const auto size=masses.size()/2;
    std::size_t width=0;for(auto n=size;n>1;n/=2) ++width;
    auto result=std::make_shared<DecisionSamplingTable>();
    result->optimizations_=policy;
    result->owners_.resize(width);
    Component component;component.offset=0;
    for(std::size_t depth=0;depth<width;++depth) {
        const auto bit=width-depth-1;component.bits.push_back(bit);result->owners_[bit]={0,depth};
    }
    result->components_.push_back(std::move(component));
    result->probabilities_.resize(size);result->flags_.resize(size);
    for(std::size_t node=1;node<size;++node) {
        const auto low=masses[node*2],high=masses[node*2+1];
        if(low<0 || high<0 || !std::isfinite(low+high)) return {};
        if(low==0 && high==0) continue;
        const Real probability=low/(low+high);
        // Preserve live rare branches: use mass queries if float ratios round
        // a nonzero child to a deterministic outcome.
        if((low!=0 && probability==0) || (high!=0 && probability==1)) return {};
        result->probabilities_[node]=probability;
        result->flags_[node]=(low!=0?1:0)|(high!=0?2:0);
    }
    return result;
}

std::shared_ptr<const DecisionSamplingTable> DecisionSamplingTable::compile(const std::vector<std::pair<Factor,std::vector<std::size_t>>>& components,std::size_t qubits,optimization::Policy policy) {
    return optimization::component_table(policy).execute({&components,nullptr,qubits,policy});
}
std::shared_ptr<const DecisionSamplingTable> DecisionSamplingTable::from_train(const TensorTrain& train,optimization::Policy policy) {
    if(!optimization::initial_state(policy).preserves_bonds())return {};
    return optimization::component_table(policy).execute({nullptr,&train,0,policy});
}
DecisionSamplingTable::Branch DecisionSamplingTable::branch(std::size_t bit,const Integer& prefix) const {
    if(bit>=owners_.size() || prefix<0 || (prefix>>owners_.size())!=0) throw std::out_of_range("sampling table prefix outside register");
    const auto [owner,depth]=owners_[bit];const auto& component=components_[owner];
    const optimization::NumericBitOperations bits(optimizations_);
    std::size_t node=1;
    for(std::size_t i=0;i<depth;++i) node=node*2+bits.test(prefix,component.bits[i]);
    const auto index=component.offset+node;
    if(flags_[index]==0) throw std::domain_error("sampling table reached zero parent");
    return {probabilities_[index],flags_[index]!=3};
}
DecisionSamplingTable::GpuView DecisionSamplingTable::gpu_view() const {
    GpuView view;view.probabilities=probabilities_;
    // Each bit stores probability base, depth, and the start of its preceding bit list.
    view.topology.resize(owners_.size()*3);
    for(std::size_t bit=0;bit<owners_.size();++bit) {
        const auto [owner,depth]=owners_[bit];const auto& component=components_[owner];
        view.topology[bit*3]=component.offset;view.topology[bit*3+1]=depth;
        view.topology[bit*3+2]=view.topology.size();
        for(std::size_t i=0;i<depth;++i) view.topology.push_back(component.bits[i]);
    }
    return view;
}

}
