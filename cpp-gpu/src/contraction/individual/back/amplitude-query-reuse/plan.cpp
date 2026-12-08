#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/individual/back/memory-aware-key-batch/strategy.hpp"
#include "carrier/common/numeric/float_lanes.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/contraction/deferred/back/ket_lowering.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"

namespace carrier {
std::vector<Number> AmplitudePlan::evaluate_many(const std::vector<Integer>& keys) const {
    const optimization::NumberProduct product(query_policy_);
    if(!query_policy_.enabled("0021")) {
        for(const auto& key:keys) AmplitudeEvaluator::validate(source_,key);
        std::vector<Number> result;result.reserve(keys.size());
        for(const auto& key:keys)result.push_back(evaluate(key));
        return result;
    }
    if(slice_execution_) return slice_execution_->evaluate_many(keys);
    for(const auto& key:keys) AmplitudeEvaluator::validate(source_,key);
    std::vector<Number> result(keys.size());
    std::map<Integer,std::vector<std::size_t>> positions;
    for(std::size_t i=0;i<keys.size();++i) positions[keys[i]].push_back(i);
    std::vector<decltype(positions)::const_iterator> unique;
    for(auto it=positions.begin();it!=positions.end();++it) unique.push_back(it);
    auto query=[&](std::size_t i) {
        const auto& [key,indices]=*unique[i];const auto value=evaluate(key);
        for(auto index:indices) result[index]=value;
    };
    if(gauss_ || pinned_front_) {
        for(std::size_t i=0;i<unique.size();++i) query(i);
        return result;
    }
    // Large queries already use all slice workers and retain one bounded arena.
    std::size_t key_batch=FloatLanes::preferred(optimizations_.enabled("0055"));
    if(wide_ && !product_ && unique.size()>1) {
        key_batch=optimization::key_batch_size({FloatLanes::preferred(optimizations_.enabled("0055")),unique.size(),WorkspaceBudget::automatic(optimizations_),source_.operations().size(),std::get<2>(boundary_->score()),is_gpu_backend(ComputeExecutor::selected())},optimizations_);
    }
    if(wide_ && !product_) for(std::size_t begin=0;begin<unique.size();begin+=key_batch) {
        const auto end=std::min(unique.size(),begin+key_batch);
        if(end-begin<2) {for(std::size_t i=begin;i<end;++i) query(i);continue;}
        std::vector<std::vector<AdaptiveFactor>> factors;std::vector<Number> scales;
        for(std::size_t i=begin;i<end;++i) {
            const auto resolved=layer_execution_?QueryPeeler::Result{unique[i]->first,1}:peeler_->resolve(unique[i]->first);scales.push_back(resolved.factor);
            factors.push_back(boundary_->bind(resolved.key));
        }
        std::optional<std::vector<Number>> batch;
        if(is_gpu_backend(ComputeExecutor::selected())) batch=ContractionPlan::floating_gpu_batch(factors,&floating_);
        else batch=ContractionPlan::floating_batch(factors,0,&floating_);
        if(batch) for(std::size_t i=begin;i<end;++i) for(auto index:unique[i]->second) result[index]=product((*batch)[i-begin],scales[i-begin]);
        else for(std::size_t i=begin;i<end;++i) query(i);
    }
    else Parallel::for_each(unique.size(),1,query,query_policy_);
    return result;
}

}
