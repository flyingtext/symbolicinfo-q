#pragma once
#include "carrier/contraction/distribution/front/temporal_separator_front.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include <deque>
#include <mutex>
namespace carrier {
// A temporal separator retains the requested output axes and sums every other
// axis only through the ordinary bounded contraction engine. No assignment or
// probability is used to remove circuit operations or source factors.
class TemporalSeparatorPlan final {
public:
    struct View {
        std::optional<ConditionalPlanCache> absolute;
        ConditionalPlanCache projective;
        Integer contracted_work;
        std::size_t separator_width;
        View(std::optional<std::vector<AdaptiveFactor>> factors,const std::vector<Integer>& outputs,
             optimization::Policy policy,const ConditionalPlanCache& ratios,Integer work,std::size_t width)
          :projective(ratios),contracted_work(std::move(work)),separator_width(width){
            if(factors)absolute.emplace(std::move(*factors),outputs,false,policy);
        }
    };
    static bool eligible(const QuantumCircuit& source,const optimization::Policy& policy) {
        return TemporalSeparatorFront::eligible(source,policy);
    }
    explicit TemporalSeparatorPlan(const QuantumCircuit& source,optimization::Policy policy={})
      :policy_(std::move(policy)),graph_(FactorGraph::born_open(source,{},policy_)),
       factors_(FactorContraction(graph_,RepresentationPolicy{.optimizations=policy_}).factors()),
       topology_(scopes(factors_)),projective_(raw_factors(graph_,policy_),graph_.outputs(),true,policy_){}
    std::shared_ptr<const View> view(const Integer& observed,bool absolute=true) const {
        if(observed<0 || (observed>>graph_.outputs().size())!=0)return {};
        const auto key=std::make_pair(observed,absolute);
        {std::lock_guard lock(mutex_);for(auto it=views_.begin();it!=views_.end();++it)if(it->first==key) {
            auto value=it->second;auto entry=std::move(*it);views_.erase(it);views_.push_back(std::move(entry));return value;
        }}
        std::set<Integer> retained;
        for(std::size_t i=0;i<graph_.outputs().size();++i)
            if(boost::multiprecision::bit_test(observed,i))retained.insert(graph_.outputs()[i]);
        const auto partial=ContractionPlan::preview(topology_,retained,6,policy_);
        // Check the remaining topology *before* doing numeric work. Removing
        // open axes here estimates conditioning cost; it does not edit factors.
        auto remaining=partial.output_scopes();
        for(auto& scope:remaining)scope.erase(std::remove_if(scope.begin(),scope.end(),
            [&](const Integer& variable){return retained.contains(variable);}),scope.end());
        const auto tail=ContractionPlan::preview(remaining,{},12,policy_);
        for(const auto& scope:tail.output_scopes())if(!scope.empty())return publish(key,{});
        const Integer bytes=partial.workspace_bytes()+tail.workspace_bytes();
        if(bytes>WorkspaceBudget::automatic(policy_))return {}; // Budget failures are transient.
        if(!absolute)return publish(key,std::make_shared<const View>(std::nullopt,graph_.outputs(),policy_,projective_,partial.work(),tail.width()));
        const auto count=std::max<std::size_t>(1,bytes.convert_to<std::size_t>());
        auto lease=WorkspaceBudget::try_reserve(count,count,policy_);if(!lease)return {};
        auto factors=partial.execute(factors_,RepresentationPolicy{.optimizations=policy_},false);
        return publish(key,std::make_shared<const View>(std::move(factors),graph_.outputs(),policy_,projective_,partial.work(),tail.width()));
    }
private:
    // Absolute eager products can underflow for an unnormalized initial state.
    // Ratios retain the original graph and use the common per-node scaled
    // executor. All open-boundary views share this one dependency cache.
    static std::vector<AdaptiveFactor> raw_factors(const FactorGraph& graph,const optimization::Policy& policy) {
        std::vector<AdaptiveFactor> result;result.reserve(graph.factors().size());
        for(const auto& factor:graph.factors())result.emplace_back(factor,policy);
        return result;
    }
    static ContractionPlan::Scopes scopes(const std::vector<AdaptiveFactor>& factors) {
        ContractionPlan::Scopes result;result.reserve(factors.size());
        for(const auto& factor:factors)result.push_back(factor.variables());
        return result;
    }
    std::shared_ptr<const View> publish(const std::pair<Integer,bool>& key,std::shared_ptr<const View> candidate) const {
        std::lock_guard lock(mutex_);
        for(const auto& entry:views_)if(entry.first==key)return entry.second;
        if(views_.size()==4)views_.pop_front();
        views_.emplace_back(key,candidate);return candidate;
    }
    optimization::Policy policy_;
    FactorGraph graph_;
    std::vector<AdaptiveFactor> factors_;
    ContractionPlan::Topology topology_;
    ConditionalPlanCache projective_;
    mutable std::mutex mutex_;
    mutable std::deque<std::pair<std::pair<Integer,bool>,std::shared_ptr<const View>>> views_;
};
}
