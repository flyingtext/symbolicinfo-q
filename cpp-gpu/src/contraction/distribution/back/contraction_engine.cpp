#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <algorithm>
#include "carrier/common/execution/parallel.hpp"
#include <stdexcept>

namespace carrier {
Real ContractionEngine::mass(const QuantumCircuit& source, const std::vector<Predicate>& conditions) const {
    return FactorContraction::mass(source.compile(optimizations_), conditions,optimizations_);
}
Distribution ContractionEngine::distribution(const QuantumCircuit& source, std::vector<Predicate> conditions) const {
    auto normalized = source.compile(optimizations_);
    Distribution result(std::move(normalized),std::move(conditions),Real(1),optimizations_);
    result.total_mass_=result.contraction_->mass(Predicate::every());
    if(result.total_mass_<=0)throw std::domain_error("distribution has zero mass");
    return result;
}
Real ContractionEngine::weight(const Number& value, WeightSemantics semantics) {
    Real result;
    if (semantics == WeightSemantics::nonnegative_weights) {
        result = value.real();
        if (result < 0) throw std::domain_error("negative distribution weight");
    } else {
        auto c = value.complex(); result = c.real*c.real+c.imag*c.imag;
    }
    (void)Number(result); return result;
}
bool ContractionEngine::matches(const Integer& key, const std::vector<Predicate>& predicates, optimization::Policy policy) {
    return std::all_of(predicates.begin(), predicates.end(), [&](const Predicate& p) { return p.matches(key,policy); });
}
Number ContractionEngine::sum(const CarrierMap& source, const Predicate& filter) const {
    auto snapshot = source.compile();
    if (snapshot.base()) throw std::domain_error("base-backed contraction needs a domain-aware backend");
    CarrierMap::Items items;
    snapshot.visit([&](const Integer& key,const Number& value){items.emplace_back(key,value);});
    std::vector<Number> values(items.size());
    Parallel::for_each(items.size(),256,[&](std::size_t i){if (filter.matches(items[i].first,optimizations_)) values[i]=items[i].second;},optimizations_);
    Number total;
    for (const auto& value:values) total=total+value;
    return total;
}
Real ContractionEngine::mass(const CarrierMap& source, WeightSemantics semantics, const std::vector<Predicate>& conditions) const {
    auto snapshot = source.compile();
    if (snapshot.base()) throw std::domain_error("base-backed distribution needs a domain-aware backend");
    CarrierMap::Items items;
    snapshot.visit([&](const Integer& key,const Number& value){items.emplace_back(key,value);});
    std::vector<Real> values(items.size());
    Parallel::for_each(items.size(),256,[&](std::size_t i) {
        const Real w=weight(items[i].second,semantics); // Validate even excluded values.
        if (matches(items[i].first,conditions,optimizations_)) values[i]=w;
    },optimizations_);
    Real total=0;
    for (const auto& value:values) total+=value;
    (void)Number(total); return total;
}
Distribution ContractionEngine::distribution(const CarrierMap& source, WeightSemantics semantics,
                                              std::vector<Predicate> conditions) const {
    auto snapshot = source.compile();
    Real total = mass(snapshot, semantics, conditions);
    if (total <= 0) throw std::domain_error("distribution has zero mass");
    return Distribution(std::move(snapshot), semantics, std::move(conditions), total,optimizations_);
}
} // namespace carrier
