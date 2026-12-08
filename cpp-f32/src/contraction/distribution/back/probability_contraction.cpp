#include "carrier/contraction/deferred/middle/lifting/gauss_phase.hpp"
#include "contraction/distribution/back/snapshot-query-lifetimes/strategy.hpp"
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "sampling/distribution/back/sampling-direct-dd/strategy.hpp"
#include "representation/deferred/middle/phase-lazy-graph/proxy.hpp"
#include "carrier/common/numeric/born_mass.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"

namespace carrier {
namespace {
Real born_mass(const Number& number) {
    return checked_born_mass(number,"invalid Born mass after reusable contraction");
}
std::optional<std::pair<Integer,Integer>> trace_assignment(const std::vector<Predicate>& conditions,const Predicate& event) {
    Integer mask=0,pattern=0;
    auto merge=[&](const Predicate& p) {
        if(p.is_all())return true;
        if(p.is_empty()){mask=0;pattern=-1;return true;}
        const auto* cube=std::get_if<Subcube>(&p.data());if(!cube)return false;
        if(pattern<0)return true;
        if(((pattern^cube->pattern)&mask&cube->mask)!=0){mask=0;pattern=-1;return true;}
        mask|=cube->mask;pattern|=cube->pattern;return true;
    };
    for(const auto& condition:conditions)if(!merge(condition))return {};
    if(!merge(event))return {};
    return std::pair<Integer,Integer>{mask,pattern};
}
}
ProbabilityContraction::ProbabilityContraction(QuantumCircuit source,std::vector<Predicate> conditions,optimization::Policy policy)
    :source_(source.with_matrix_sharing(policy.enabled("0162",source.matrix_sharing()))),conditions_(std::move(conditions)),optimizations_(std::move(policy)),
     graph_source_(optimization::phase_graph_source([source=source_,conditions=conditions_,policy=optimizations_]{return FactorGraph::born_open(source,conditions,policy);},optimizations_)) {}
std::shared_ptr<const ProbabilityContraction::Prepared> ProbabilityContraction::prepare(bool allow_product) const {
    if(optimizations_.enabled("0026") && !allow_product) if(auto existing=std::atomic_load(&prepared_);existing && !existing->product) return existing;
    auto& published=allow_product?prepared_:fallback_;
    return optimization::SnapshotQuery(optimizations_).get(published,[&] {
    // Never hold an initialization lock while submitting work to the shared pool.
    // Racing callers may compute candidates; only one immutable result is published.
    std::optional<ProductStateSum> product;
    if(allow_product) {
        std::vector<QuantumOperation> filters;
        for(const auto& condition:conditions_) filters.emplace_back(QuantumFilter{condition});
        product=ProductStateSum::compile(source_.appended_many(std::move(filters)),64,optimizations_);
    }
    auto graph=product?std::make_shared<const FactorGraph>(FactorGraph::from_factors({},{},optimizations_)):graph_source_->get();
    // An all-output frontier on a wide register can be exponentially more
    // expensive than its conditional queries. Stop eager elimination at small
    // local buckets; leave the rest deferred until output assignments arrive.
    // This limits preparation work only: no factors or amplitudes are dropped.
    const std::size_t preparation_scope=source_.qubits()>16?6:16;
    auto frontier=FactorContraction::prepare_queries(*graph,preparation_scope,true,optimizations_);
    ConditionalPlanCache queries(frontier.factors(),graph->outputs(),false,optimizations_);
    auto decision=product?std::optional<DecisionMassPlan>{}:DecisionMassPlan::compile(frontier.factors(),graph->outputs(),16384,optimizations_);
    auto lazy=product && product->terms()>=2?ProductMassSource::compile(*product,optimizations_):std::shared_ptr<const ProductMassSource>{};
    auto candidate=std::make_shared<const Prepared>(Prepared{std::move(graph),std::move(frontier),std::move(product),std::move(queries),std::move(decision),std::move(lazy)});
    return candidate;
    });
}
std::shared_ptr<const TemporalSeparatorPlan> ProbabilityContraction::temporal() const {
    return optimization::SnapshotQuery(optimizations_).checked(temporal_ready_,temporal_,[&]() -> std::shared_ptr<const TemporalSeparatorPlan> {
        const auto* mode=std::getenv("CARRIER_TEMPORAL_SEPARATOR");
        if(mode && std::string_view(mode)=="0")return {};
        if(source_.qubits()<=16 && !(mode && std::string_view(mode)=="1"))return {};
        if(!TemporalSeparatorPlan::eligible(source_,optimizations_))return {};
        return std::make_shared<const TemporalSeparatorPlan>(source_,optimizations_);
    });
}
std::shared_ptr<const PhaseMassPlan> ProbabilityContraction::phase_mass() const {
    // Phase execution only joins its own parallel groups; publish once so
    // concurrent marginal queries do not allocate duplicate dense workspaces.
    return optimization::SnapshotQuery(optimizations_).once(phase_once_,phase_,[&]{return PhaseMassPlan::compile(source_,conditions_,optimizations_);});
}
std::shared_ptr<const GaussPhasePlan> ProbabilityContraction::gauss_phase() const {
    return optimization::SnapshotQuery(optimizations_).once(gauss_once_,gauss_,[&]{
        return GaussPhasePlan::compile(source_,optimizations_,GaussPhasePlan::Use::probability);
    });
}
bool ProbabilityContraction::uses_gauss() const {
    return trace_assignment(conditions_,Predicate::every()) && gauss_phase();
}
bool ProbabilityContraction::prefer_phase_mass_sampling() const {
    if(uses_gauss())return true;
    if(!optimizations_.enabled("0101") || !optimizations_.enabled("0103"))return false;
    const auto width=source_.qubits();
    if(width<1 || width>=Integer(std::numeric_limits<std::size_t>::digits))return false;
    const auto n=detail::index(width),states=std::size_t(1)<<n;
    // Conservative room for the phase executor, probability tree and sampling
    // metadata. Do not compile a full-register alternative for a wide chain.
    constexpr auto bytes_per_state=4*sizeof(Complex)+4*sizeof(Real)+sizeof(unsigned char);
    if(states>WorkspaceBudget::automatic(optimizations_)/bytes_per_state)return false;
    // Dense phase evaluation costs O(n*2^n). Chain recognition may cost O(T*n^2)
    // and edge preparation revisits T terms per boundary assignment. Prefer the
    // dense candidate once T*n >= 2^n; this is a heuristic, not an equivalence rule.
    const auto threshold=states/n+(states%n!=0);
    std::size_t terms=0;
    for(const auto& op:source_.operations())if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
        terms+=std::min(threshold-terms,phase->angles.size());
        terms+=std::min(threshold-terms,phase->exact_angles.size());
        if(terms==threshold)break;
    }
    if(terms<threshold)return false;
    // Actual policy, representation and backend capability checks remain in the
    // common executor. Publish once; subsequent probability queries reuse it.
    return bool(phase_mass());
}
std::shared_ptr<const PhaseTracePlan> ProbabilityContraction::phase_trace() const {
    return optimization::SnapshotQuery(optimizations_).once(trace_once_,trace_,[&]() -> std::shared_ptr<const PhaseTracePlan> {
        if(source_.qubits()<=16 || !trace_assignment(conditions_,Predicate::every()))return {};
        // Keep low-rank coupling problems on the general/product routes.
        // Six independent characters span at most 64 coupling terms;
        // local phases do not increase the coupling rank.
        std::map<unsigned,Integer> basis;
        auto character=[&](Integer mask) {
            if(mask==0 || (mask&(mask-1))==0 || basis.size()>6)return;
            while(mask!=0) {
                const auto pivot=boost::multiprecision::msb(mask);
                auto [it,inserted]=basis.emplace(pivot,mask);
                if(inserted)break;
                mask^=it->second;
            }
        };
        for(const auto& op:source_.operations())if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(const auto& [mask,angle]:phase->angles)if(angle!=0)character(mask);
            for(const auto& [mask,angle]:phase->exact_angles)if(!angle.zero())character(mask);
        }
        if(basis.size()>6)return PhaseTracePlan::compile(source_,optimizations_);
        return {};
    });
}
Real ProbabilityContraction::mass_reusable(const Predicate& event) const {
    if(auto assignment=trace_assignment(conditions_,event))if(auto plan=temporal()) {
        const auto& [mask,pattern]=*assignment;
        if(pattern<0)return 0;
        if(auto view=plan->view(mask))return born_mass(view->absolute->mass(mask,pattern));
    }
    if(auto phase=phase_mass()) return phase->mass(event);
    if(auto trace=phase_trace())if(auto assignment=trace_assignment(conditions_,event)) {
        const auto& [mask,pattern]=*assignment;
        return pattern<0?Real(0):trace->mass(mask,pattern);
    }
    if(source_.initial_state() && source_.operations().empty()) {
        auto conditions=conditions_;conditions.push_back(event);return FactorContraction::mass(source_,conditions,optimizations_);
    }
    const auto prepared=prepare(event.is_all() || std::holds_alternative<Subcube>(event.data()));
    if(prepared->product) {
        if(event.is_all()) return born_mass(prepared->product->mass(0,0));
        const auto& cube=std::get<Subcube>(event.data());
        return born_mass(prepared->product->mass(cube.mask,cube.pattern));
    }
    if(prepared->decision) {
        if(event.is_all()) return born_mass(prepared->decision->mass(0,0));
        if(const auto* cube=std::get_if<Subcube>(&event.data())) return born_mass(prepared->decision->mass(cube->mask,cube->pattern));
    }
    if(const auto* cube=std::get_if<Subcube>(&event.data()))
        if(auto result=prepared->frontier.product_mass(prepared->graph->outputs(),cube->mask,cube->pattern)) return born_mass(*result);
    if(const auto* cube=std::get_if<Subcube>(&event.data()))
        return born_mass(prepared->queries.mass(cube->mask,cube->pattern));
    auto cursor=prepared->frontier.with_observations(prepared->graph->observations({event}));
    cursor=cursor.contracted();
    return born_mass(cursor.result());
}
std::array<Real,2> ProbabilityContraction::split_reusable(const Predicate& parent,const Integer& bit) const {
    if(bit<0 || bit>=source_.qubits())throw std::out_of_range("split bit outside quantum register");
    if(auto assignment=trace_assignment(conditions_,parent))if(auto plan=temporal()) {
        const auto& [mask,pattern]=*assignment;
        if(pattern<0)return {0,0};
        if(auto view=plan->view(mask|(Integer(1)<<detail::index(bit)))) {
            const auto values=view->absolute->split(mask,pattern,detail::index(bit));
            return {born_mass(values[0]),born_mass(values[1])};
        }
    }
    if(auto phase=phase_mass()) return phase->split(parent,bit);
    if(bit<0 || bit>=source_.qubits())throw std::out_of_range("split bit outside quantum register");
    if(auto trace=phase_trace())if(auto assignment=trace_assignment(conditions_,parent)) {
        const auto& [mask,pattern]=*assignment;
        return pattern<0?std::array<Real,2>{0,0}:trace->split(mask,pattern,detail::index(bit),false);
    }
    if(source_.initial_state() && source_.operations().empty()) {
        auto conditions=conditions_;conditions.push_back(parent);
        const Integer flag=Integer(1)<<detail::index(bit);
        conditions.push_back(Predicate::subcube(flag,0));const auto left=FactorContraction::mass(source_,conditions,optimizations_);
        conditions.back()=Predicate::subcube(flag,flag);return {left,FactorContraction::mass(source_,conditions,optimizations_)};
    }
    const auto prepared=prepare(parent.is_all() || std::holds_alternative<Subcube>(parent.data()));
    if(prepared->product) {
        Integer mask=0,pattern=0;
        if(const auto* cube=std::get_if<Subcube>(&parent.data())) {mask=cube->mask;pattern=cube->pattern;}
        const Integer flag=Integer(1)<<detail::index(bit);
        if((mask&flag)!=0) {
            const auto value=born_mass(prepared->product->mass(mask,pattern));
            return (pattern&flag)==0?std::array<Real,2>{value,Real(0)}:std::array<Real,2>{Real(0),value};
        }
        return {born_mass(prepared->product->mass(mask|flag,pattern)),born_mass(prepared->product->mass(mask|flag,pattern|flag))};
    }
    if(prepared->decision && (parent.is_all() || std::holds_alternative<Subcube>(parent.data()))) {
        Integer mask=0,pattern=0;
        if(const auto* cube=std::get_if<Subcube>(&parent.data())) {mask=cube->mask;pattern=cube->pattern;}
        const Integer flag=Integer(1)<<detail::index(bit);
        if((mask&flag)!=0) {
            const auto value=born_mass(prepared->decision->mass(mask,pattern));
            return (pattern&flag)==0?std::array<Real,2>{value,0}:std::array<Real,2>{0,value};
        }
        return {born_mass(prepared->decision->mass(mask|flag,pattern)),born_mass(prepared->decision->mass(mask|flag,pattern|flag))};
    }
    if(const auto* cube=std::get_if<Subcube>(&parent.data())) {
        Integer flag=0; optimization::NumericBitOperations(optimizations_).set(flag,detail::index(bit));
        if((cube->mask&flag)==0) {
            auto left=prepared->frontier.product_mass(prepared->graph->outputs(),cube->mask|flag,cube->pattern);
            if(left) {
                auto right=prepared->frontier.product_mass(prepared->graph->outputs(),cube->mask|flag,cube->pattern|flag);
                return {born_mass(*left),born_mass(*right)};
            }
        }
    }
    if(parent.is_all() || std::holds_alternative<Subcube>(parent.data())) {
        Integer mask=0,pattern=0;
        if(const auto* cube=std::get_if<Subcube>(&parent.data())) {mask=cube->mask;pattern=cube->pattern;}
        const auto values=prepared->queries.split(mask,pattern,detail::index(bit));
        return {born_mass(values[0]),born_mass(values[1])};
    }
    const auto cursor=prepared->frontier.with_observations(prepared->graph->observations({parent}));
    const auto values=cursor.split(prepared->graph->outputs()[detail::index(bit)]);
    return {born_mass(values[0]),born_mass(values[1])};
}
std::array<Real,2> ProbabilityContraction::conditional_split_reusable(const Predicate& parent,const Integer& bit) const {
    if(bit<0 || bit>=source_.qubits())throw std::out_of_range("split bit outside quantum register");
    if(auto assignment=trace_assignment(conditions_,parent))if(auto plan=temporal()) {
        const auto& [mask,pattern]=*assignment;
        if(pattern<0)return {0,0};
        if(auto view=plan->view(mask|(Integer(1)<<detail::index(bit)),false)) {
            const auto values=view->projective.conditional_split(mask,pattern,detail::index(bit));
            return {born_mass(values[0]),born_mass(values[1])};
        }
    }
    if(bit<0 || bit>=source_.qubits()) throw std::out_of_range("split bit outside quantum register");
    if(!parent.is_all() && !std::holds_alternative<Subcube>(parent.data())) throw std::invalid_argument("conditional split needs subcube");
    if(auto phase=phase_mass()) return phase->split(parent,bit);
    if(auto trace=phase_trace())if(auto assignment=trace_assignment(conditions_,parent)) {
        const auto& [mask,pattern]=*assignment;
        return pattern<0?std::array<Real,2>{0,0}:trace->split(mask,pattern,detail::index(bit),true);
    }
    const auto prepared=prepare(false);
    Integer mask=0,pattern=0;
    if(const auto* cube=std::get_if<Subcube>(&parent.data())) {mask=cube->mask;pattern=cube->pattern;}
    if(auto values=optimization::DirectDecisionBranch{}.execute({prepared->decision?&*prepared->decision:nullptr,mask,pattern,detail::index(bit),optimizations_}))
        return {born_mass((*values)[0]),born_mass((*values)[1])};
    auto cache=optimization::SnapshotQuery(optimizations_).get(sampling_,[&] {
        return std::make_shared<const ConditionalPlanCache>(prepared->frontier.factors(),prepared->graph->outputs(),true,optimizations_);
    });
    const auto values=cache->conditional_split(std::move(mask),std::move(pattern),detail::index(bit));
    return {born_mass(values[0]),born_mass(values[1])};
}
std::shared_ptr<const DecisionSamplingTable> ProbabilityContraction::sampling_table() const {
    if(gauss_phase() && trace_assignment(conditions_,Predicate::every()))return {};
    if(auto phase=phase_mass()) {
        return optimization::SnapshotQuery(optimizations_).once(phase_table_once_,phase_table_,[&]{return DecisionSamplingTable::from_masses(phase->masses(),optimizations_);});
    }
    if(source_.initial_state() && source_.operations().empty() && conditions_.empty()) {
        if(auto table=optimization::SnapshotQuery(optimizations_).checked(initial_table_checked_,initial_table_,[&] {
            return DecisionSamplingTable::from_train(*source_.initial_state(),optimizations_);
        }))return table;
    }
    for(const auto& prepared:{std::atomic_load(&prepared_),std::atomic_load(&fallback_)})
        if(optimizations_.enabled("0020") && prepared && prepared->decision && prepared->decision->sampling_table()) return prepared->decision->sampling_table();
    return {};
}
Real ProbabilityContraction::mass(const Predicate& event) const {
    if(auto assignment=trace_assignment(conditions_,event))if(auto gauss=gauss_phase())
        return assignment->second<0?Real(0):gauss->marginal(assignment->first,assignment->second);

    try { return mass_reusable(event); }
    catch(const InvalidBornMass& original) {
        // Rebuild from the source with this observation present before reduction.
        // Do not reuse rounded intermediate factors from the failed frontier.
        auto conditions=conditions_; conditions.push_back(event);
        try { return FactorContraction::mass(source_,conditions,optimizations_); }
        catch(const InvalidBornMass& retry) {
            throw InvalidBornMass(std::string(original.what())+"; observation-specific retry: "+retry.what());
        }
    }
}
std::array<Real,2> ProbabilityContraction::split(const Predicate& parent,const Integer& bit) const {
    if(auto assignment=trace_assignment(conditions_,parent))if(auto gauss=gauss_phase()) {
        const auto& [mask,pattern]=*assignment;
        if(pattern<0)return {};
        const Integer flag=Integer(1)<<detail::index(bit);
        if((mask&flag)!=0) {
            const auto value=gauss->marginal(mask,pattern);
            return (pattern&flag)==0?std::array<Real,2>{value,0}:std::array<Real,2>{0,value};
        }
        return {gauss->marginal(mask|flag,pattern),gauss->marginal(mask|flag,pattern|flag)};
    }

    try { return split_reusable(parent,bit); }
    catch(const InvalidBornMass& original) {
        auto conditions=conditions_; conditions.push_back(parent);
        const Integer flag=Integer(1)<<detail::index(bit);
        try {
            conditions.push_back(Predicate::subcube(flag,0));
            const auto left=FactorContraction::mass(source_,conditions,optimizations_);
            conditions.back()=Predicate::subcube(flag,flag);
            return {left,FactorContraction::mass(source_,conditions,optimizations_)};
        } catch(const InvalidBornMass& retry) {
            throw InvalidBornMass(std::string(original.what())+"; split retry: "+retry.what());
        }
    }
}
std::array<Real,2> ProbabilityContraction::conditional_split(const Predicate& parent,const Integer& bit) const {
    if(auto assignment=trace_assignment(conditions_,parent))if(auto gauss=gauss_phase()) {
        const auto& [mask,pattern]=*assignment;
        if(pattern<0)return {};
        const Integer flag=Integer(1)<<detail::index(bit);
        if((mask&flag)==0)return gauss->sampling_split(mask,pattern,detail::index(bit));
        // A conditioning predicate may already fix the next sampler bit.
        const auto mass=gauss->sampling_split(mask^flag,pattern&~flag,detail::index(bit));
        return (pattern&flag)==0?std::array<Real,2>{mass[0],0}:std::array<Real,2>{0,mass[1]};
    }

    const auto exact_product_retry=[&]() -> std::optional<std::array<Real,2>> {
        const auto prepared=prepare(true);
        if(!prepared->product) return {};
        Integer mask=0,pattern=0;
        if(const auto* cube=std::get_if<Subcube>(&parent.data())) {mask=cube->mask;pattern=cube->pattern;}
        return prepared->product->exact_conditional_split(mask,pattern,detail::index(bit));
    };
    try {
        const auto values=conditional_split_reusable(parent,bit);
        // A rounded zero is not proof of an impossible prefix. Recover its
        // conditional ratio from exact stored product coefficients when possible.
        if(values[0]==0 && values[1]==0)
            if(auto exact=exact_product_retry()) return *exact;
        return values;
    }
    catch(const InvalidBornMass& original) {
        if(auto exact=exact_product_retry()) return *exact;
        // Preserve a common projective scale for both branches, even when their
        // absolute prefix mass would underflow. Apply the parent before lowering.
        auto conditions=conditions_; conditions.push_back(parent);
        const auto graph=FactorGraph::born_open(source_,conditions,optimizations_);
        std::vector<AdaptiveFactor> factors;
        for(const auto& factor:graph.factors()) factors.emplace_back(factor,optimizations_);
        ConditionalPlanCache fresh(std::move(factors),graph.outputs(),true,optimizations_);
        try {
            const auto values=fresh.conditional_split(0,0,detail::index(bit));
            return {born_mass(values[0]),born_mass(values[1])};
        } catch(const InvalidBornMass& retry) {
            throw InvalidBornMass(std::string(original.what())+"; conditional retry: "+retry.what());
        }
    }
}
ConditionalPlanCache::Stats ProbabilityContraction::query_stats() const {
    ConditionalPlanCache::Stats result{};
    if(auto prepared=std::atomic_load(&prepared_)) result=prepared->queries.stats();
    if(auto sampling=std::atomic_load(&sampling_)) {
        const auto stats=sampling->stats();result.plans+=stats.plans;result.hits+=stats.hits;
        result.misses+=stats.misses;result.shared_boundaries+=stats.shared_boundaries;
    }
    return result;
}
Integer ProbabilityContraction::decision_nodes() const {
    if(gauss_phase() && trace_assignment(conditions_,Predicate::every()))return 0;
    if(auto phase=phase_mass()) return Integer(phase->nodes());
    if(auto prepared=std::atomic_load(&prepared_);prepared && prepared->decision) return Integer(prepared->decision->nodes());
    return 0;
}
std::array<Integer,3> ProbabilityContraction::phase_bound_stats() const {
    if(gauss_phase() && trace_assignment(conditions_,Predicate::every()))return {};
    if(auto trace=phase_trace())return trace->bound_stats();
    return {};
}
std::optional<bool> ProbabilityContraction::bounded_choice(const Predicate& parent,std::size_t bit,
                                                          const std::function<Real()>& uniform) const {
    if(gauss_phase() && trace_assignment(conditions_,parent))return {};
    if(auto trace=phase_trace())if(auto assignment=trace_assignment(conditions_,parent)) {
        const auto& [mask,pattern]=*assignment;
        if(pattern>=0)return trace->choose(mask,pattern,bit,uniform);
    }
    return {};
}
std::shared_ptr<LazyProductBranch> ProbabilityContraction::lazy_split(const Predicate& parent,std::size_t bit) const {
    if(gauss_phase() && trace_assignment(conditions_,parent))return {};
    if(phase_mass() || phase_trace()) return {};
    if(!parent.is_all() && !std::holds_alternative<Subcube>(parent.data())) return {};
    if(source_.initial_state() && source_.operations().empty()) return {};
    const auto prepared=prepare();if(!prepared->lazy) return {};
    Integer mask=0,pattern=0;
    if(const auto* cube=std::get_if<Subcube>(&parent.data())) {mask=cube->mask;pattern=cube->pattern;}
    return std::make_shared<LazyProductBranch>(prepared->lazy,std::move(mask),std::move(pattern),bit,optimizations_);
}
ProductMassSource::Stats ProbabilityContraction::lazy_stats() const {
    if(auto prepared=std::atomic_load(&prepared_);prepared && prepared->lazy) return prepared->lazy->stats();
    return {};
}
} // namespace carrier
