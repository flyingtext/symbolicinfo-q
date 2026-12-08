#include "contraction/deferred/back/local-variable-ordinals/strategy.hpp"
namespace carrier::optimization {
ContractionPlan OrdinalLabels::execute(LabelPlanningRequest request) const {
    if(request.remapped)*request.remapped=false;
    const auto& source=request.source;const auto& retained=request.retained;
    const auto strategy=request.order;const auto limit=request.limit;

    // Machine-sized labels already fit inline in cpp_int. Do not construct an
    // ordered set and remapping tables for each candidate ordering in that case.
    bool machine_labels=true;
    for(const auto& scope:source)for(const auto& variable:scope)
        if(variable>std::numeric_limits<std::size_t>::max()) {machine_labels=false;break;}
    if(machine_labels)return ContractionPlan::greedy_local(source,retained,strategy,limit,request.policy);
    if(request.remapped)*request.remapped=true;
    std::set<Integer> unique;for(const auto& scope:source)unique.insert(scope.begin(),scope.end());
    std::vector<Integer> labels(unique.begin(),unique.end());ContractionPlan::Scopes local=source;
    std::map<Integer,std::size_t> ordinal;for(std::size_t i=0;i<labels.size();++i)ordinal.emplace(labels[i],i);
    for(auto& scope:local)for(auto& v:scope)v=ordinal.at(v);
    std::set<Integer> pins;for(const auto& v:retained)if(auto it=ordinal.find(v);it!=ordinal.end())pins.emplace(it->second);
    auto plan=ContractionPlan::greedy_local(local,pins,strategy,limit,request.policy);
    for(auto& step:plan.steps_.mutable_values())step.variable=labels[detail::index(step.variable)];
    for(auto& scope:plan.output_scopes_.mutable_values())for(auto& v:scope)v=labels[detail::index(v)];
    for(auto& v:plan.largest_scope_.mutable_values())v=labels[detail::index(v)];
    return plan;

}
ContractionPlan OriginalLabels::execute(LabelPlanningRequest request) const {
    if(request.remapped)*request.remapped=false;
    return ContractionPlan::greedy_local(request.source,request.retained,request.order,request.limit,request.policy);
}
}
