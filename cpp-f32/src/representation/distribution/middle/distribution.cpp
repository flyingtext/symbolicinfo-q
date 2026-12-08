#include "carrier/contraction/distribution/middle/observable.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/representation/distribution/middle/distribution.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"

namespace carrier {
Distribution::Distribution(QuantumCircuit source, std::vector<Predicate> conditions, Real total,optimization::Policy policy)
    : quantum_(std::make_shared<const QuantumCircuit>(std::move(source))),
      semantics_(WeightSemantics::squared_magnitude), conditions_(std::move(conditions)), total_mass_(std::move(total)) {
    optimizations_=std::move(policy);
    contraction_=std::make_shared<ProbabilityContraction>(*quantum_,conditions_,optimizations_);
}
Distribution::Distribution(CarrierMap source, WeightSemantics semantics, std::vector<Predicate> conditions, Real total,optimization::Policy policy)
    : source_(source), semantics_(semantics), conditions_(std::move(conditions)), total_mass_(std::move(total)),optimizations_(std::move(policy)) {}
std::shared_ptr<const ChainPhasePlan> Distribution::chain_sampling_plan() const {
    if(!quantum_ || quantum_->qubits()<=16 || !conditions_.empty())return {};
    // Runtime switches and memory changes must not be hidden by memoization.
    if(!ChainPhasePlan::enabled(optimizations_))return {};
    const auto budget=WorkspaceBudget::automatic(optimizations_);
    {std::lock_guard lock(sampling_plan_->mutex);
     if(sampling_plan_->budget==budget || (sampling_plan_->plan && sampling_plan_->plan->required_workspace_bytes()<=budget))return sampling_plan_->plan;}
    // Non-worker misses share one compilation. A pool worker never waits on
    // a compiler that may itself be joining tasks in this pool.
    std::unique_lock building(sampling_plan_->build_mutex,std::defer_lock);
    if(!building.try_lock() && !Parallel::worker_thread())building.lock();
    {std::lock_guard lock(sampling_plan_->mutex);
     if(sampling_plan_->budget==budget || (sampling_plan_->plan && sampling_plan_->plan->required_workspace_bytes()<=budget))return sampling_plan_->plan;}
    std::shared_ptr<const ChainPhasePlan> plan;
    if(!contraction_ || !contraction_->prefer_phase_mass_sampling())plan=ChainPhasePlan::compile(*quantum_,optimizations_);
    {std::lock_guard lock(sampling_plan_->mutex);
     if(sampling_plan_->budget==budget || (sampling_plan_->plan && sampling_plan_->plan->required_workspace_bytes()<=budget))return sampling_plan_->plan;
     sampling_plan_->plan=plan;sampling_plan_->budget=budget;}
    return plan;
}
const std::vector<Distribution::WeightedEntry>& Distribution::indexed_weights() const {
    std::call_once(map_index_->once,[&] {
        std::vector<WeightedEntry> entries;
        source_.visit([&](const Integer& key,const Number& value){
            if(ContractionEngine::matches(key,conditions_,optimizations_)) {
                auto weight=ContractionEngine::weight(value,semantics_);
                if(weight!=0)entries.push_back({key,std::move(weight),entries.size()});
            }
        });
        std::stable_sort(entries.begin(),entries.end(),[](const auto& a,const auto& b){return a.key<b.key;});
        map_index_->entries=std::move(entries);
    });
    return map_index_->entries;
}
std::pair<Integer,Integer> Distribution::key_bounds() const {
    if (quantum_) return {0, Integer(1)<<detail::index(quantum_->qubits())};
    const auto& entries=indexed_weights();
    if(entries.empty())throw std::domain_error("distribution has empty support");
    return {entries.front().key,Integer(entries.back().key+1)};
}
std::shared_ptr<const DecisionSamplingTable> Distribution::sampling_table() const {
    if(!optimizations_.enabled("0088"))return {};
    return contraction_?contraction_->sampling_table():nullptr;
}
Real Distribution::probability(const Predicate& event) const {
    auto conditions = conditions_;
    // Aligned binary intervals are prefix subcubes, avoiding range comparator factors.
    auto query = event;
    if (quantum_) {
        if (const auto* range = std::get_if<Range>(&event.data()); range && range->lower && range->upper) {
            const Integer size = *range->upper-*range->lower;
            const Integer end = Integer(1)<<detail::index(quantum_->qubits());
            if (size > 0 && (size & (size-1)) == 0 && *range->lower >= 0 &&
                *range->upper <= end && (*range->lower % size) == 0)
                query = Predicate::subcube(end-size, *range->lower);
        }
    }
    if (quantum_) return contraction_->mass(query)/total_mass_;
    conditions.push_back(std::move(query));
    return ContractionEngine().mass(source_, semantics_, conditions)/total_mass_;
}
std::vector<Real> Distribution::probabilities(const std::vector<Predicate>& events) const {
    std::vector<Real> result(events.size());
    Parallel::for_each(events.size(),1,[&](std::size_t i){result[i]=probability(events[i]);},optimizations_);
    return result;
}
std::shared_ptr<LazyProductBranch> Distribution::lazy_split(const Integer& lower,const Integer& upper) const {
    if(!quantum_) return {};
    const Integer size=upper-lower,end=Integer(1)<<detail::index(quantum_->qubits());
    if(size<2 || lower<0 || upper>end || (size&(size-1))!=0 || lower%size!=0) return {};
    const auto bit=boost::multiprecision::msb(size)-1;
    return contraction_->lazy_split(Predicate::subcube(end-size,lower),bit);
}
std::array<Real,2> Distribution::probability_split(const Integer& lower,const Integer& upper) const {
    if (upper-lower<2) throw std::invalid_argument("split interval must contain at least two keys");
    const Integer size=upper-lower, middle=lower+size/2;
    if (quantum_) {
        const Integer end=Integer(1)<<detail::index(quantum_->qubits());
        if (lower>=0 && upper<=end && (size&(size-1))==0 && lower%size==0) {
            Integer bit=0;
            for (Integer width=size; width>2; width>>=1) ++bit;
            auto masses=contraction_->split(Predicate::subcube(end-size,lower),bit);
            for (auto& mass:masses) mass/=total_mass_;
            return masses;
        }
        return {probability(Predicate::between(lower,middle)),probability(Predicate::between(middle,upper))};
    }
    std::array<Real,2> masses{Real(0),Real(0)};
    const auto& entries=indexed_weights();
    auto begin=std::lower_bound(entries.begin(),entries.end(),lower,[](const auto& entry,const Integer& key){return entry.key<key;});
    auto end=std::lower_bound(begin,entries.end(),upper,[](const auto& entry,const Integer& key){return entry.key<key;});
    std::vector<const WeightedEntry*> selected;selected.reserve(end-begin);
    for(auto it=begin;it!=end;++it)selected.push_back(&*it);
    // Key permutations can change visit order. Retain the original sum order.
    std::sort(selected.begin(),selected.end(),[](auto a,auto b){return a->ordinal<b->ordinal;});
    for(auto entry:selected)masses[entry->key<middle?0:1]+=entry->weight;
    for (auto& mass:masses) mass/=total_mass_;
    return masses;
}
std::array<Real,2> Distribution::sampling_split(const Integer& lower,const Integer& upper) const {
    if(upper-lower<2) throw std::invalid_argument("split interval must contain at least two keys");
    if(quantum_) {
        const Integer size=upper-lower,end=Integer(1)<<detail::index(quantum_->qubits());
        if(lower>=0 && upper<=end && (size&(size-1))==0 && lower%size==0) {
            if(contraction_->uses_gauss()) {
                const auto bit=boost::multiprecision::msb(size)-1;
                return contraction_->conditional_split(Predicate::subcube(end-size,lower),Integer(bit));
            }
            if(optimizations_.enabled("0020") && quantum_->qubits()<=64) {
                const auto masses=probability_split(lower,upper);
                if(std::isfinite(masses[0]+masses[1]) && std::max(masses[0],masses[1])>=0x1p-64f) return masses;
            }
            const auto bit=boost::multiprecision::msb(size)-1;
            return contraction_->conditional_split(Predicate::subcube(end-size,lower),Integer(bit));
        }
    }
    return probability_split(lower,upper);
}
std::optional<bool> Distribution::bounded_choice(const Integer& lower,const Integer& upper,
                                                const std::function<Real()>& uniform) const {
    if(!quantum_)return {};
    const Integer size=upper-lower,end=Integer(1)<<detail::index(quantum_->qubits());
    if(size<2 || lower<0 || upper>end || (size&(size-1))!=0 || lower%size!=0)return {};
    return contraction_->bounded_choice(Predicate::subcube(end-size,lower),boost::multiprecision::msb(size)-1,uniform);
}
std::map<std::string,Integer> Distribution::contraction_statistics() const {
    if(!contraction_) return {};
    const auto stats=contraction_->query_stats();
    const auto lazy=contraction_->lazy_stats();
    const auto bounded=contraction_->phase_bound_stats();
    return {{"plans",stats.plans},{"cache_hits",stats.hits},{"node_evaluations",stats.misses},
            {"shared_boundaries",stats.shared_boundaries},{"decision_nodes",contraction_->decision_nodes()},
            {"lazy_cross_terms",lazy.cross_terms},{"lazy_skipped_terms",lazy.skipped_terms},{"lazy_decisions",lazy.decisions},
            {"phase_bound_queries",bounded[0]},{"phase_bound_decisions",bounded[1]},{"phase_bound_fallbacks",bounded[2]}};
}
Real Distribution::marginal(Integer mask, Integer pattern) const {
    return probability(Predicate::subcube(std::move(mask), std::move(pattern)));
}
Distribution Distribution::conditioned(Predicate event) const {
    auto conditions = conditions_; conditions.push_back(std::move(event));
    return quantum_ ? ContractionEngine(optimizations_).distribution(*quantum_,std::move(conditions)) :
        ContractionEngine(optimizations_).distribution(source_, semantics_, std::move(conditions));
}
Number Distribution::expectation(const std::function<Number(const Integer&)>& observable) const {
    const optimization::NumberProduct product(optimizations_);
    Number result;
    if (quantum_) {
        const Integer end = Integer(1)<<detail::index(quantum_->qubits());
        for (Integer start=0;start<end;) {
            const Integer remaining=end-start;
            const auto capacity=Parallel::concurrency();
            const auto count=remaining<Integer(capacity)?detail::index(remaining):capacity;
            std::vector<Real> weights(count);
            Parallel::for_each(count,1,[&](std::size_t i){weights[i]=marginal(end-1,Integer(start+i));},optimizations_);
            // User callbacks keep their existing serial order and need not be thread-safe.
            for (std::size_t i=0;i<count;++i) if (weights[i]!=0)
                result=result+product(Number(weights[i]),observable(Integer(start+i)));
            start+=count;
        }
        return result;
    }
    source_.visit([&](const Integer& key, const Number& value) {
        if (ContractionEngine::matches(key, conditions_,optimizations_)) {
            auto w = ContractionEngine::weight(value, semantics_);
            if (w != 0) result = result+product(Number(w),observable(key));
        }
    });
    return result/Number(total_mass_);
}
Real Distribution::parity_expectation(Integer mask) const {
    if(quantum_ && conditions_.empty())
        if(auto values=observable_parities(*quantum_,{mask},optimizations_))return values->front();
    return 1-2*probability(Predicate::parity(std::move(mask)));
}
} // namespace carrier
