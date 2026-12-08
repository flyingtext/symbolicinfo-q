#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "sampling/distribution/back/lazy-certificate/strategy.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
namespace carrier {
LazyProductBranch::LazyProductBranch(std::shared_ptr<const ProductMassSource> source,Integer mask,Integer pattern,std::size_t bit,optimization::Policy policy)
    :source_(std::move(source)),mask_(std::move(mask)),pattern_(std::move(pattern)),bit_(bit),optimizations_(std::move(policy)) {
    const optimization::NumericBitOperations bits(optimizations_);
    if(!source_ || bit_>=source_->qubits_ || mask_<0 || pattern_<0) throw std::invalid_argument("invalid lazy branch");
    mask_&=(Integer(1)<<source_->qubits_)-1;
    std::vector<std::array<Rational,2>> diagonal(source_->terms_.size());
    for(std::size_t i=0;i<source_->terms_.size();++i) for(bool high:{false,true}) {
        if((pattern_&mask_)!=pattern_ || (bits.test(mask_,bit_) && bits.test(pattern_,bit_)!=high)) continue;
        const auto& term=source_->terms_[i];Rational value=term.scale.norm();
        for(std::size_t q=0;q<source_->qubits_;++q) {
            if(q==bit_) value*=term.wires[q][high].norm();
            else if(bits.test(mask_,q)) value*=term.wires[q][bits.test(pattern_,q)].norm();
            else value*=term.wires[q][0].norm()+term.wires[q][1].norm();
        }
        diagonal[i][high]=value;partial_[high]+=value;
    }
    auto plan=optimization::interference_pairs(optimizations_).execute({diagonal});
    pairs_=std::move(plan.pairs);remaining_=std::move(plan.remaining);
}
Rational LazyProductBranch::contribution(const Pair& pair,bool high) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(pair.bounds[high]==0) return 0;
    const auto& a=source_->terms_[pair.left];const auto& b=source_->terms_[pair.right];
    auto value=a.scale*b.scale.conjugated();
    for(std::size_t q=0;q<source_->qubits_;++q) {
        auto local=[&](bool bit){return a.wires[q][bit]*b.wires[q][bit].conjugated();};
        if(q==bit_) value=value*local(high);
        else if(bits.test(mask_,q)) value=value*local(bits.test(pattern_,q));
        else value=value*(local(false)+local(true));
    }
    return Rational(2*value.real);
}
LazyProductBranch::Choice LazyProductBranch::choose(const std::function<Real()>& random) const {
    return optimization::certificate_strategy(optimizations_).execute({*this,random});
}
}
