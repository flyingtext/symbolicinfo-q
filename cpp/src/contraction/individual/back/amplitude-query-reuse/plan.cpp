#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"

namespace carrier {
std::vector<Number> AmplitudePlan::evaluate_many(const std::vector<Integer>& keys) const {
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
    Parallel::for_each(unique.size(),1,[&](std::size_t i) {
        const auto& [key,indices]=*unique[i];
        const auto value=evaluate(key);
        for(auto index:indices) result[index]=value;
    },query_policy_);
    return result;
}

}
