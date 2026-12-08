#pragma once
#include <string_view>
#include "carrier/contraction/deferred/back/shared_plan_vector.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
#include <set>
#include <mutex>

namespace carrier::optimization { class OuterContraction; class MemoConditioningRanking; class OrdinalLabels; class OriginalLabels; class FixedPointRefinement; class SoaBatch; }
namespace carrier {
struct ConditionedComputeGraph;
// Immutable topology with bounded memoization keyed by immutable input identities.
class ContractionPlan final {
public:
    using Scopes=std::vector<std::vector<Integer>>;
    // A caller can reuse this immutable shape across retained sets and preview
    // limits without rehashing every arbitrary-precision variable identifier.
    class Topology {
        friend class ContractionPlan;
        std::shared_ptr<const Scopes> source_;
        std::size_t fingerprint_;
    public:
        explicit Topology(Scopes scopes):source_(std::make_shared<const Scopes>(std::move(scopes))),fingerprint_(fingerprint(*source_)){}
        const Scopes& scopes() const {return *source_;}
        static std::size_t fingerprint(const Scopes& source) {
            std::size_t hash=0;
            auto combine=[&](std::size_t value){hash^=value+std::size_t(0x9e3779b9)+(hash<<6)+(hash>>2);};
            combine(source.size());
            for(const auto& scope:source){combine(scope.size());for(const auto& variable:scope)combine(std::hash<Integer>{}(variable));}
            return hash;
        }
    };
    static ContractionPlan compile(const Topology&,const std::set<Integer>& retained = {},optimization::Policy policy = {});
    static ContractionPlan preview(const Topology&,const std::set<Integer>& retained = {},
        std::size_t limit=std::numeric_limits<std::size_t>::max(),optimization::Policy policy = {});

    static std::vector<AdaptiveFactor> refine(std::vector<AdaptiveFactor>,
        const std::set<Integer>& retained = {},const RepresentationPolicy& policy = {},std::size_t max_scope=4);
    static ContractionPlan compile(const Scopes& scopes,const std::set<Integer>& retained = {},optimization::Policy policy = {});
    static ContractionPlan preview(const Scopes& scopes,const std::set<Integer>& retained = {},
        std::size_t limit=std::numeric_limits<std::size_t>::max(),optimization::Policy policy = {});
    const Scopes& output_scopes() const { return output_scopes_; }
    std::size_t candidates() const { return candidates_; }
    std::vector<AdaptiveFactor> execute(const std::vector<AdaptiveFactor>& factors,
                                       const RepresentationPolicy& policy,bool allow_gpu=true) const;
    struct ConditioningStats { Integer granular_carriers=0,granular_splits=0; Integer assignments=0, evaluated_nodes=0, reused_nodes=0, workers=0, gray_transitions=0; };
    static std::optional<std::vector<AdaptiveFactor>> sliced(
        const std::vector<AdaptiveFactor>& factors,const RepresentationPolicy& policy,
        const std::set<Integer>& retained,std::size_t max_scope,std::size_t memo_units,
        const Integer& workspace_bytes = 0,ConditioningStats* statistics = nullptr,bool allow_granular=true);
    // Float-only scalar contraction. Numeric workspaces share a total byte budget;
    // exact non-Boolean integer networks continue through the generic executor.
    class FloatSession {
    public:
        explicit FloatSession(optimization::Policy policy = {}) : optimizations_(std::move(policy)) {}
        const optimization::Policy& optimizations() const { return optimizations_; }
    private:
        friend class ContractionPlan;
        const optimization::Policy optimizations_;
        std::mutex mutex_, batch_mutex_;
        std::shared_ptr<void> program_, batch_program_;
        std::size_t automatic_budget_=0,batch_budget_=0,batch_width_=0;
    };
    struct FloatStats {Integer granular_leaf_work=0;std::size_t granular_carriers=0,granular_splits=0; std::size_t cuts=0, workers=0, workspace_bytes=0, width=0; Integer assignments=0; std::size_t reused_nodes=0, evaluated_nodes=0, recovered_cuts=0, exchanged_cuts=0; bool reused_plan=false;std::size_t memo_tables=0,memo_bytes=0;bool outer_contraction=false;Integer evaluated_assignments=0;};
    // Compile tiny local contractions on CPU; the public bound is capped at four axes.
    static std::vector<AdaptiveFactor> compact(const std::vector<AdaptiveFactor>&,std::size_t max_scope=3,optimization::Policy policy = {});
    static std::optional<Number> floating_sum(const std::vector<AdaptiveFactor>&,
        std::size_t max_scope=22, std::size_t workspace_bytes=0,
        FloatStats* statistics=nullptr, FloatSession* session=nullptr,ConditionedComputeGraph* capture=nullptr,bool allow_granular=true,std::int64_t* binary_exponent=nullptr);
    struct FloatBatchStats {std::size_t input_reads=0;std::size_t soa_width=0,scalar_keys=0;std::size_t reused_nodes=0,evaluated_nodes=0,fused_steps=0,scaling_fallbacks=0,workspace_bytes=0;};
    static std::optional<std::vector<Number>> floating_batch(const std::vector<std::vector<AdaptiveFactor>>&,std::size_t workspace_bytes=0,FloatSession* session=nullptr,FloatBatchStats* statistics=nullptr);
    static std::optional<std::vector<Number>> floating_gpu_batch(const std::vector<std::vector<AdaptiveFactor>>&,FloatSession* session=nullptr);
    const Integer& work() const { return work_; }
    const Integer& execution_cost() const {return execution_cost_;}
    std::size_t width() const { return width_; }
    const Integer& workspace_bytes() const { return workspace_bytes_; }
    const std::vector<Integer>& largest_scope() const { return largest_scope_; }
private:
    template<std::size_t Width> static std::optional<std::vector<Number>> floating_batch_impl(const std::vector<std::vector<AdaptiveFactor>>&,std::size_t,FloatSession*,FloatBatchStats*);
    friend class optimization::OuterContraction;
    friend class optimization::SoaBatch;
    friend class optimization::MemoConditioningRanking;
    friend class optimization::OrdinalLabels;
    friend class optimization::OriginalLabels;
    friend class optimization::FixedPointRefinement;
    static std::vector<AdaptiveFactor> refine_impl(std::vector<AdaptiveFactor>,const std::set<Integer>&,const RepresentationPolicy&,std::size_t);
    friend class FactorNetworkCompiler;
    friend class ConditionalPlanCache;
    static ContractionPlan compile_uncached(const Scopes&,const std::set<Integer>&,optimization::Policy);
    static ContractionPlan cached(const Scopes&,const std::set<Integer>&,std::size_t,bool,optimization::Policy,
        std::optional<std::size_t> fingerprint={},std::shared_ptr<const Scopes> owner={});
    struct Memo;
    std::shared_ptr<Memo> memo_;
    static ContractionPlan greedy_local(const Scopes&,const std::set<Integer>&,unsigned,std::size_t,optimization::Policy policy={});
    static ContractionPlan greedy(const Scopes&,const std::set<Integer>&,unsigned strategy,std::size_t limit=std::numeric_limits<std::size_t>::max(),optimization::Policy policy={});
    struct Step { Integer variable; std::vector<std::size_t> inputs; std::size_t level; };
    void record_plan(const std::vector<AdaptiveFactor>&,std::string_view kind,
                     std::size_t cuts,std::optional<Integer> work_items={},std::size_t dense_inputs=0) const;
    std::size_t inputs_=0,width_=0,candidates_=1,intermediate_scope_=0;
    unsigned order_strategy_=0;
    detail::SharedPlanVector<std::vector<Integer>> output_scopes_;
    Integer work_=0,workspace_bytes_=0,execution_cost_=0;
    detail::SharedPlanVector<Integer> largest_scope_;
    detail::SharedPlanVector<Step> steps_;
    detail::SharedPlanVector<std::vector<std::size_t>> layers_;
    detail::SharedPlanVector<std::size_t> outputs_;
};
}
