#include "sampling/distribution/back/lazy-certificate/strategy.hpp"
namespace carrier {
LazyProductBranch::Choice LazyProductBranch::choose_impl(const std::function<Real()>& random,bool certified) const {
    std::lock_guard lock(mutex_);std::optional<Rational> uniform;
    if(!certified)while(next_<pairs_.size()) {
        const auto& pair=pairs_[next_++];
        for(bool high:{false,true}) {partial_[high]+=contribution(pair,high);remaining_[high]-=pair.bounds[high];}
        ++source_->cross_;
    }
    auto finish=[&](bool high,bool deterministic) {
        ++source_->decisions_;source_->skipped_+=pairs_.size()-next_;return Choice{high,deterministic};
    };
    if(certified)prepare_intervals();
    if(certified && bounded_masses_) {
        const auto& mass=*bounded_masses_;
        if(mass[0][0]>0 && mass[1][0]>0) {
            const auto value=random();
            if(value<0 || value>=1) throw std::invalid_argument("uniform value outside [0,1)");
            uniform=exact_decimal(value);if(!uniform) throw std::length_error("uniform rational expansion budget");
            if(*uniform*(mass[0][0]+mass[1][1])<mass[0][0]) return finish(false,false);
            if(*uniform*(mass[0][1]+mass[1][0])>=mass[0][1]) return finish(true,false);
        }
    }
    // Overlapping intervals (including cancellation and underflow) retain the
    // existing exact rational proof and consume no additional random value.
    for(;;) {
        std::array<Rational,2> low,high;
        for(std::size_t i=0;i<2;++i) {low[i]=partial_[i]-remaining_[i];if(low[i]<0) low[i]=0;high[i]=partial_[i]+remaining_[i];}
        if(high[0]==0 && low[1]>0) return finish(true,true);
        if(high[1]==0 && low[0]>0) return finish(false,true);
        if(high[0]+high[1]<=0) throw std::domain_error("empty lazy conditional support");
        // Do not consume RNG until both branches are proven nonzero. This
        // preserves deterministic-path RNG semantics even under interference.
        if(low[0]>0 && low[1]>0) {
            if(!uniform) {
                const auto value=random();
                if(value<0 || value>=1) throw std::invalid_argument("uniform value outside [0,1)");
                uniform=exact_decimal(value);if(!uniform) throw std::length_error("uniform rational expansion budget");
            }
            if(*uniform*(low[0]+high[1])<low[0]) return finish(false,false);
            if(*uniform*(high[0]+low[1])>=high[0]) return finish(true,false);
        }
        if(next_==pairs_.size()) throw std::logic_error("exact branch failed to resolve");
        const auto& pair=pairs_[next_++];
        for(bool high_branch:{false,true}) {partial_[high_branch]+=contribution(pair,high_branch);remaining_[high_branch]-=pair.bounds[high_branch];}
        ++source_->cross_;
    }
}
}
namespace carrier::optimization {
LazyProductBranch::Choice CertifiedChoice::execute(CertificateRequest r) const {return r.branch.choose_impl(r.random,true);}
LazyProductBranch::Choice CompleteChoice::execute(CertificateRequest r) const {return r.branch.choose_impl(r.random,false);}
}
