#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "sampling/distribution/back/lazy-certificate/strategy.hpp"
#include "sampling/distribution/back/selected-child/strategy.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
#include "carrier/contraction/distribution/back/conditional_mass_batch.hpp"
namespace carrier {
LazyProductBranch::LazyProductBranch(std::shared_ptr<const ProductMassSource> source,Integer mask,Integer pattern,std::size_t bit,optimization::Policy policy)
    :LazyProductBranch(std::move(source),std::move(mask),std::move(pattern),bit,{},std::move(policy)) {}
LazyProductBranch::LazyProductBranch(std::shared_ptr<const ProductMassSource> source,Integer mask,Integer pattern,std::size_t bit,std::vector<ExactComplex> coefficients,optimization::Policy policy)
    :coefficients_(std::move(coefficients)),source_(std::move(source)),mask_(std::move(mask)),pattern_(std::move(pattern)),bit_(bit),optimizations_(std::move(policy)) {
    const optimization::NumericBitOperations bits(optimizations_);
    if(!source_ || bit_>=source_->qubits_ || mask_<0 || pattern_<0) throw std::invalid_argument("invalid lazy branch");
    mask_&=(Integer(1)<<source_->qubits_)-1;
    prefix_=optimizations_.enabled("0084") && source_->prefixes_.enabled() && mask_==(((Integer(1)<<source_->qubits_)-1)^((Integer(1)<<(bit_+1))-1)) && (pattern_&mask_)==pattern_;
    if(prefix_ && coefficients_.empty()) {
        for(const auto& term:source_->terms_) {
            auto coefficient=term.scale;
            for(std::size_t q=bit_+1;q<source_->qubits_;++q) coefficient=coefficient*term.wires[q][bits.test(pattern_,q)];
            coefficients_.push_back(std::move(coefficient));
        }
    }
    std::vector<std::array<Rational,2>> diagonal(source_->terms_.size());
    for(std::size_t i=0;i<source_->terms_.size();++i) for(bool high:{false,true}) {
        if((pattern_&mask_)!=pattern_ || (bits.test(mask_,bit_) && bits.test(pattern_,bit_)!=high)) continue;
        const auto& term=source_->terms_[i];Rational value=term.scale.norm();
        if(prefix_) value=coefficients_[i].norm()*term.wires[bit_][high].norm()*source_->prefixes_.norms[i][bit_];
        else for(std::size_t q=0;q<source_->qubits_;++q) {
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
    if(prefix_) {
        auto value=coefficients_[pair.left]*coefficients_[pair.right].conjugated();
        value=value*source_->prefixes_.overlaps[pair.left*source_->terms_.size()+pair.right][bit_];
        return Rational(2*(value*a.wires[bit_][high]*b.wires[bit_][high].conjugated()).real);
    }
    auto value=a.scale*b.scale.conjugated();
    for(std::size_t q=0;q<source_->qubits_;++q) {
        auto local=[&](bool bit){return a.wires[q][bit]*b.wires[q][bit].conjugated();};
        if(q==bit_) value=value*local(high);
        else if(bits.test(mask_,q)) value=value*local(bits.test(pattern_,q));
        else value=value*(local(false)+local(true));
    }
    return Rational(2*value.real);
}
std::shared_ptr<LazyProductBranch> LazyProductBranch::child(bool high,bool* created) const {
    return optimization::child_strategy(optimizations_).execute({*this,high,created});
}
void LazyProductBranch::prepare_intervals() const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(!optimizations_.enabled("0086"))return;
    if(intervals_checked_) return;
    intervals_checked_=true;
    if(pairs_.empty() || next_!=0) return;
    // Pack both branches of each sparse product overlap; fixed wires become
    // zero in the excluded branch. Walsh terms use this same product lowering.
    const auto width=std::uint32_t(5+8*(prefix_?bit_+1:source_->qubits_));
    const auto tile=std::min<std::size_t>(256,262144/width);
    if(!tile) return;
    std::array<std::array<Rational,2>,2> masses{{{partial_[0],partial_[0]},{partial_[1],partial_[1]}}};
    for(std::size_t start=0;start<pairs_.size();start+=tile) {
        std::vector<Real> input;bool representable=true;
        auto append=[&](const ExactComplex& value) {
            for(const auto* component:{&value.real,&value.imag}) {
                const auto number=decimal_value(*component);const auto exact=exact_decimal(number);
                if(!exact || *exact!=*component) representable=false;
                input.push_back(number);
            }
        };
        const auto end=std::min(pairs_.size(),start+tile);
        for(std::size_t i=start;i<end;++i) {
            const auto& pair=pairs_[i];const auto& a=source_->terms_[pair.left];const auto& b=source_->terms_[pair.right];
            append(prefix_?coefficients_[pair.left]:a.scale);append(prefix_?coefficients_[pair.right]:b.scale);
            auto wire=[&](std::size_t q) {
                for(const auto* term:{&a,&b}) for(bool high:{false,true}) {
                    const bool excluded=bits.test(mask_,q) && bits.test(pattern_,q)!=high;
                    append(excluded?ExactComplex{}:term->wires[q][high]);
                }
            };
            for(std::size_t q=0;q<(prefix_?bit_+1:source_->qubits_);++q) if(q!=bit_) wire(q);
            wire(bit_);input.push_back(2);
        }
        if(!representable) return;
        const auto output=ConditionalMassBatch::evaluate(input,width,true,optimizations_);if(!output) return;
        for(const auto& row:*output) for(std::size_t branch=0;branch<2;++branch) {
            const auto lo=exact_decimal(row[branch*2]),hi=exact_decimal(row[branch*2+1]);
            if(!lo || !hi || *lo>*hi) return;
            masses[branch][0]+=*lo;masses[branch][1]+=*hi;
        }
    }
    for(auto& mass:masses) {if(mass[0]<0) mass[0]=0;if(mass[1]<mass[0]) return;}
    bounded_masses_=std::move(masses);
}
LazyProductBranch::Choice LazyProductBranch::choose(const std::function<Real()>& random) const {
    return optimization::certificate_strategy(optimizations_).execute({*this,random});
}
}
