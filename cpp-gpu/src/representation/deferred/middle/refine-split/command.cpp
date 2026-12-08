#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "representation/deferred/middle/refine-split/command.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
namespace carrier {
std::vector<AdaptiveFactor> AdaptiveFactor::decomposed_impl(const RepresentationPolicy& policy) const {
    const optimization::NumberProduct product(policy.optimizations);
    const optimization::NumericBitOperations bits(policy.optimizations);
    using namespace tensor_detail;
    if(variables().size()<2 || !policy.trial_work || units()>policy.trial_work)
        return {with_optimizations(policy.optimizations)};
    // Explore structural gains even when converting this one tensor would not
    // reduce its storage. Every accepted split strictly reduces child scopes.
    auto split=[&](const Factor& raw)->std::vector<AdaptiveFactor> {
        const auto& entries=raw.spectrum?*raw.spectrum:raw.entries;
        if(entries.empty()) return {};
        std::vector<Integer> partitions;
        for(std::size_t axis=0;axis<raw.variables.size();++axis) partitions.push_back(Integer(1)<<axis);
        for(std::size_t width=2;width+1<raw.variables.size();++width) partitions.push_back((Integer(1)<<width)-1);
        std::size_t remaining=policy.trial_work;
        for(const auto& partition:partitions) {
            if(entries.size()>remaining) break;
            remaining-=entries.size();
            std::vector<Integer> left_scope,right_scope;
            for(std::size_t axis=0;axis<raw.variables.size();++axis)
                (bits.test(partition,axis)?left_scope:right_scope).push_back(raw.variables[axis]);
            std::map<Integer,std::map<Integer,Number>> rows;
            for(const auto& [key,value]:entries) {
                Integer left=0,right=0;std::size_t l=0,r=0;
                for(std::size_t axis=0;axis<raw.variables.size();++axis) {
                    if(bits.test(partition,axis)) {if(bits.test(key,axis))bits.set(left,l);++l;}
                    else {if(bits.test(key,axis))bits.set(right,r);++r;}
                }
                rows[left].emplace(right,value);
            }
            const auto& pivot=rows.begin()->second;
            std::map<Integer,Number> multipliers;
            bool equal=true;
            for(const auto& [label,row]:rows) {
                if(row.size()!=pivot.size()) {equal=false;break;}
                if(!std::equal(row.begin(),row.end(),pivot.begin(),[](const auto& a,const auto& b){return a.first==b.first;})) {equal=false;break;}
                // Cheap sign cases first. General proportional rows require
                // an exact rational certificate, including representability of
                // the ratio in this backend's existing numeric precision.
                Number ratio;
                if(row.begin()->second==pivot.begin()->second) ratio=1;
                else if(row.begin()->second==-pivot.begin()->second) ratio=-1;
                else {
                    const auto a=ExactComplex::from(pivot.begin()->second),b=ExactComplex::from(row.begin()->second);
                    if(!a || !b) {equal=false;break;}
                    const auto quotient=*b / *a;
                    try {ratio=quotient.number();} catch(const std::exception&) {equal=false;break;}
                    const auto stored=ExactComplex::from(ratio);
                    if(!stored || *stored!=quotient) {equal=false;break;}
                }
                const bool sign=ratio==Number(1) || ratio==Number(-1);
                const auto exact_ratio=sign?std::optional<ExactComplex>{}:ExactComplex::from(ratio);
                auto other=row.begin();
                for(const auto& [key,value]:pivot) {
                    if(key!=other->first) {equal=false;break;}
                    try {if(product(value,ratio)!=other->second) {equal=false;break;}}
                    catch(const std::overflow_error&) {equal=false;break;}
                    catch(const std::domain_error&) {equal=false;break;}
                    if(!sign) {
                        const auto a=ExactComplex::from(value),b=ExactComplex::from(other->second);
                        if(!a || !b || *a * *exact_ratio!=*b) {equal=false;break;}
                    }
                    ++other;
                }
                if(!equal) break;
                multipliers.emplace(label,std::move(ratio));
            }
            if(!equal) continue;
            AdaptiveFactor left=raw.spectrum
                ?AdaptiveFactor(WalshSpectrum(std::move(left_scope),std::move(multipliers),policy.optimizations),policy.optimizations)
                :AdaptiveFactor(Factor{std::move(left_scope),std::move(multipliers)},policy.optimizations);
            AdaptiveFactor right=raw.spectrum
                ?AdaptiveFactor(WalshSpectrum(std::move(right_scope),pivot,policy.optimizations),policy.optimizations)
                :AdaptiveFactor(Factor{std::move(right_scope),pivot},policy.optimizations);
            auto result=right.decomposed(policy),other=left.decomposed(policy);
            result.insert(result.end(),std::make_move_iterator(other.begin()),std::make_move_iterator(other.end()));
            return result;
        }
        return {};
    };
    if(const auto* f=std::get_if<Factor>(value_.get())) {
        if(auto result=split(*f);!result.empty()) return result;
    } else if(const auto* w=std::get_if<WalshSpectrum>(value_.get())) {
        if(auto result=split(Factor{variables(),{},w->coefficients()});!result.empty()) return result;
    }
    // DD reduction can reveal inactive axes; frequency cancellation can reveal
    // a product hidden in an assignment table. Bound these optional conversions.
    if(backend()==TensorBackend::walsh && units()<policy.minimum_entries) return {with_optimizations(policy.optimizations)};
    if(policy.walsh && backend()!=TensorBackend::walsh) try {
        auto w=backend()==TensorBackend::dd
            ?std::get<DecisionDiagram>(*value_).with_optimizations(policy.optimizations).walsh(policy.trial_work)
            :WalshSpectrum::from_sparse(std::get<Factor>(*value_),policy.trial_work,policy.optimizations);
        if(auto result=split(Factor{variables(),{},w.coefficients()});!result.empty()) return result;
    } catch(const ConversionLimit&) {}
    if(policy.dd) try {
        auto dd=backend()==TensorBackend::dd?std::get<DecisionDiagram>(*value_)
            :backend()==TensorBackend::walsh
                ?DecisionDiagram::from_walsh(std::get<WalshSpectrum>(*value_),policy.trial_work,policy.optimizations)
                :DecisionDiagram::from_sparse(std::get<Factor>(*value_),policy.trial_work,policy.optimizations);
        if(auto result=split(dd.sparse(policy.trial_work,policy.optimizations));!result.empty()) return result;
    } catch(const ConversionLimit&) {}
    return {optimized(policy)};
}

}
namespace carrier::optimization {
std::vector<AdaptiveFactor> ExactDecomposition::execute(const AdaptiveFactor& source,const RepresentationPolicy& policy) const {
    return source.decomposed_impl(policy);
}
}
