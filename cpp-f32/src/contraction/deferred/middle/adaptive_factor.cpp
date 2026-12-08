#include "carrier/common/execution/run_telemetry.hpp"
#include "carrier/common/numeric/storage_size.hpp"
#include "representation/deferred/middle/shared-immutable-tables/proxy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/middle/readonly-partial-contraction/strategy.hpp"
#include "representation/deferred/middle/normalization-cache/proxy.hpp"
#include "representation/deferred/middle/conversion-outcome-cache/proxy.hpp"
#include "representation/deferred/middle/representation-choice/strategy.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include "carrier/common/numeric/binary_scale.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
#include "carrier/common/execution/parallel.hpp"
#include <deque>
namespace carrier {
using namespace tensor_detail;
AdaptiveFactor::AdaptiveFactor(const Factor& f,optimization::Policy policy) : storage_policy_(policy) {
    if(f.spectrum) {
        if(!f.entries.empty()) throw std::invalid_argument("factor cannot hold both values and spectrum");
        value_=std::make_shared<const Storage>(WalshSpectrum(f.variables,*f.spectrum,policy));
    } else value_=std::make_shared<const Storage>(canonical_factor(f,optimization::NumericBitOperations(policy)));
}
std::shared_ptr<const AdaptiveFactor::Storage> AdaptiveFactor::copy_storage(const std::shared_ptr<const Storage>& source,optimization::Policy policy) {
    return optimization::ImmutableFactorStorage(policy).copy(source,[](const Storage& storage)->Storage {
        return std::visit([](const auto& value)->Storage {
            if constexpr(std::is_same_v<std::decay_t<decltype(value)>,DecisionDiagram>) return value.detached();
            else return value;
        },storage);
    });
}
AdaptiveFactor::AdaptiveFactor(std::shared_ptr<const Storage> value,optimization::Policy policy)
    : storage_policy_(policy),value_(copy_storage(value,policy)) {}
AdaptiveFactor::AdaptiveFactor(WalshSpectrum source,optimization::Policy policy)
    : storage_policy_(policy),value_(std::make_shared<const Storage>(std::move(source))) {}
AdaptiveFactor::AdaptiveFactor(DecisionDiagram source)
    : AdaptiveFactor(std::make_shared<const Storage>(source),source.optimizations()) {}
AdaptiveFactor::AdaptiveFactor(const AdaptiveFactor& source)
    : storage_policy_(source.storage_policy_),value_(copy_storage(source.value_,source.storage_policy_)),scale_hint_(source.scale_hint_) {}
AdaptiveFactor& AdaptiveFactor::operator=(const AdaptiveFactor& source) {
    if(this!=&source) {AdaptiveFactor copied(source);*this=std::move(copied);}
    return *this;
}
const std::vector<Integer>& AdaptiveFactor::variables() const {
    return std::visit([](const auto& f)->const std::vector<Integer>& {
        if constexpr(std::is_same_v<std::decay_t<decltype(f)>,Factor>) return f.variables;
        else return f.variables();
    },*value_);
}
TensorBackend AdaptiveFactor::backend() const { return static_cast<TensorBackend>(value_->index()); }
std::size_t AdaptiveFactor::units() const {
    return std::visit([](const auto& f)->std::size_t {
        using T=std::decay_t<decltype(f)>;
        if constexpr(std::is_same_v<T,Factor>) return f.entries.size();
        else if constexpr(std::is_same_v<T,WalshSpectrum>) return f.coefficients().size();
        else return f.nodes();
    },*value_);
}
Integer AdaptiveFactor::storage_bytes() const {
    return sizeof(Storage)+std::visit([](const auto& value)->Integer {
        using T=std::decay_t<decltype(value)>;
        if constexpr(std::is_same_v<T,Factor>)return detail::variable_storage(value.variables)+detail::entry_storage(value.entries)+
            (value.spectrum?detail::entry_storage(*value.spectrum):Integer(0));
        else if constexpr(std::is_same_v<T,WalshSpectrum>)return detail::variable_storage(value.variables())+detail::entry_storage(value.coefficients());
        else return value.storage_bytes();
    },*value_);
}
bool AdaptiveFactor::zero() const {
    if(backend()!=TensorBackend::dd) return units()==0;
    return units()==1 && at(0).is_zero();
}
AdaptiveFactor AdaptiveFactor::with_optimizations(optimization::Policy policy) const {
    if(const auto* dd=std::get_if<DecisionDiagram>(value_.get());dd && dd->optimizations()!=policy)
        return AdaptiveFactor(dd->with_optimizations(policy));
    AdaptiveFactor result(value_,policy);
    result.scale_hint_=scale_hint_;
    return result;
}
Number AdaptiveFactor::at(const Integer& assignment) const {
    if(assignment<0 || (assignment>>variables().size())!=0) throw std::out_of_range("factor assignment outside scope");
    return std::visit([&](const auto& f)->Number {
        if constexpr(std::is_same_v<std::decay_t<decltype(f)>,Factor>) {
            auto it=f.entries.find(assignment); return it==f.entries.end()?Number(0):it->second;
        } else return f.at(assignment);
    },*value_);
}
DecisionDiagram AdaptiveFactor::diagram(optimization::Policy policy) const {
    if(const auto* f=std::get_if<Factor>(value_.get())) return DecisionDiagram::from_sparse(*f,std::numeric_limits<std::size_t>::max(),policy);
    if(const auto* w=std::get_if<WalshSpectrum>(value_.get())) return DecisionDiagram::from_walsh(*w,std::numeric_limits<std::size_t>::max(),policy);
    return std::get<DecisionDiagram>(*value_).with_optimizations(policy);
}
Number AdaptiveFactor::contract(const Integer& mask,const Integer& pattern,optimization::Policy policy) const {
    if(const auto* dd=std::get_if<DecisionDiagram>(value_.get())) {
        const AdaptiveFactor selected(dd->with_optimizations(policy));
        return optimization::partial_contraction(policy).contract(selected,mask,pattern,policy);
    }
    return optimization::partial_contraction(policy).contract(*this,mask,pattern,policy);
}
AdaptiveFactor AdaptiveFactor::conditioned(const Integer& variable,bool value,optimization::Policy policy) const {
    if(const auto* dd=std::get_if<DecisionDiagram>(value_.get())) {
        const AdaptiveFactor selected(dd->with_optimizations(policy));
        return optimization::partial_contraction(policy).conditioned(selected,variable,value,policy);
    }
    return optimization::partial_contraction(policy).conditioned(*this,variable,value,policy);
}
AdaptiveFactor AdaptiveFactor::added(const AdaptiveFactor& other,optimization::Policy policy) const {
    return AdaptiveFactor(diagram(policy).added(other.diagram(policy)));
}
AdaptiveFactor AdaptiveFactor::optimized(const RepresentationPolicy& policy) const {
    auto result=with_optimizations(policy.optimizations);
    result.value_=optimization::conversion_result<Storage>({value_,policy,[&] {
        auto selected=optimization::choose_representation({*this,policy});
        return std::pair{selected.value_,selected.units()};
    }});
    if(result.value_!=value_) result.scale_hint_.reset();
    if(const auto* dd=std::get_if<DecisionDiagram>(result.value_.get());dd && dd->optimizations()!=policy.optimizations)
        result.value_=std::make_shared<const Storage>(dd->with_optimizations(policy.optimizations));
    if(!policy.optimizations.enabled("0002"))result.value_=copy_storage(result.value_,policy.optimizations);
    return result;
}
AdaptiveFactor AdaptiveFactor::multiplied(const AdaptiveFactor& other,const RepresentationPolicy& policy) const {
    const optimization::NumericBitOperations bits(policy.optimizations);
    const optimization::NumberProduct product(policy.optimizations);
    auto scope=joined(variables(),other.variables());
    if(zero() || other.zero()) return RunTelemetry::factor_result(AdaptiveFactor(Factor{std::move(scope),{}},policy.optimizations));
    if(const auto* a=std::get_if<Factor>(value_.get())) if(const auto* b=std::get_if<Factor>(other.value_.get())) {
        Factor result{scope,{}};
        std::vector<std::size_t> a_shared,b_shared;
        for (std::size_t i=0;i<a->variables.size();++i) {
            auto it=std::lower_bound(b->variables.begin(),b->variables.end(),a->variables[i]);
            if (it!=b->variables.end() && *it==a->variables[i]) {
                a_shared.push_back(i); b_shared.push_back(static_cast<std::size_t>(it-b->variables.begin()));
            }
        }
        auto project=[&bits](const Integer& key,const std::vector<std::size_t>& positions) {
            Integer result=0;
            for (std::size_t i=0;i<positions.size();++i) if (bits.test(key,positions[i])) bits.set(result,i);
            return result;
        };
        // Join on the shared assignment instead of testing the entire A x B product.
        std::map<Integer,std::vector<std::pair<Integer,const Number*>>> index;
        for (const auto& [key,value]:b->entries)
            index[project(key,b_shared)].emplace_back(embed(key,b->variables,scope,bits),&value);
        const auto& lookup=index;
        std::vector<decltype(a->entries.begin())> rows;
        for (auto it=a->entries.begin();it!=a->entries.end();++it) rows.push_back(it);
        std::vector<std::map<Integer,Number>> products(rows.size());
        const auto matches=b->entries.size()/std::max(std::size_t(1),index.size());
        Parallel::for_each(rows.size(),std::max(std::size_t(1),std::size_t(4096)/(matches+1)),[&](std::size_t row) {
            const auto& [ka,va]=*rows[row];
            const auto found=lookup.find(project(ka,a_shared));
            if (found==lookup.end()) return;
            const Integer output=embed(ka,a->variables,scope,bits);
            for (const auto& [kb,vb]:found->second) add(products[row],output|kb,product(va,*vb));
        },policy.optimizations);
        // Each joined assignment identifies a unique input pair.
        for (auto& row:products) result.entries.merge(row);
        return RunTelemetry::factor_result(AdaptiveFactor(result,policy.optimizations).optimized(policy));
    }
    if(backend()!=TensorBackend::dd && other.backend()!=TensorBackend::dd) try {
        auto spectrum=[&](const AdaptiveFactor& f) {
            if(const auto* w=std::get_if<WalshSpectrum>(f.value_.get())) return *w;
            return WalshSpectrum::from_sparse(std::get<Factor>(*f.value_),policy.trial_work,policy.optimizations);
        };
        auto a=spectrum(*this),b=spectrum(other);
        // Sparse-frequency multiplication itself is required work, not a trial.
        return RunTelemetry::factor_result(AdaptiveFactor(a.multiplied(b,policy.optimizations),policy.optimizations).optimized(policy));
    } catch(const ConversionLimit&) {}
    return RunTelemetry::factor_result(AdaptiveFactor(diagram(policy.optimizations).multiplied(other.diagram(policy.optimizations))).optimized(policy));
}
AdaptiveFactor AdaptiveFactor::summed(const Integer& variable,const RepresentationPolicy& policy) const {
    if(const auto* dd=std::get_if<DecisionDiagram>(value_.get())) {
        const AdaptiveFactor selected(dd->with_optimizations(policy.optimizations));
        return RunTelemetry::factor_result(optimization::partial_contraction(policy.optimizations).summed(selected,variable,policy));
    }
    return RunTelemetry::factor_result(optimization::partial_contraction(policy.optimizations).summed(*this,variable,policy));
}
} // namespace carrier

namespace carrier {
AdaptiveFactor AdaptiveFactor::rescaled(optimization::Policy policy) const {
    auto compute=[&]() -> AdaptiveFactor {
    if(const auto* dd=std::get_if<DecisionDiagram>(value_.get())) return AdaptiveFactor(dd->with_optimizations(policy).rescaled());
    const auto* sparse=std::get_if<Factor>(value_.get());
    const auto& entries=sparse?sparse->entries:std::get<WalshSpectrum>(*value_).coefficients();
    int exponent=scale_hint_.value_or(std::numeric_limits<int>::min());
    if(!scale_hint_) for(const auto& [key,value]:entries) {(void)key;exponent=std::max(exponent,BinaryScale::exponent(value));}
    if(exponent==std::numeric_limits<int>::min() || exponent==0) return with_optimizations(policy);
    std::map<Integer,Number> scaled;
    for(const auto& [key,value]:entries) {auto v=BinaryScale::apply(value,exponent);if(!v.is_zero()) scaled.emplace(key,std::move(v));}
    if(sparse) return AdaptiveFactor(Factor{sparse->variables,std::move(scaled)},policy);
    return AdaptiveFactor(WalshSpectrum(variables(),std::move(scaled),policy),policy);
    };
    auto result=with_optimizations(policy);
    result.value_=optimization::normalization_result<Storage>({value_,units(),policy,[&] {
        auto normalized=compute();return std::pair{normalized.value_,normalized.units()};
    }});
    result.scale_hint_.reset();
    if(!policy.enabled("0002"))result.value_=copy_storage(result.value_,policy);
    return result;
}
}
