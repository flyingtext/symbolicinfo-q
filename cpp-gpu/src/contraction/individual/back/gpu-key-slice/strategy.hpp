#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "contraction/deferred/back/gpu-uniform/strategy.hpp"
#include "contraction/deferred/back/boundary-pattern/proxy.hpp"
#include <bit>
#include <map>
#include <span>
namespace carrier::optimization {
class GpuKeyConditioningBatch final : public StageAction<Semantic::individual,Engine::contraction> {
public:
 static ConditionedComputeGraph single(const ConditionedComputeGraph& source,std::size_t key){
  if(!source.key_count || key>=source.key_count || source.inputs.empty() || source.constants.empty() ||
     (source.constant_rows.empty()?source.constants.size()%source.key_count!=0:source.constant_rows.size()!=source.inputs.size()*source.key_count))
   throw std::invalid_argument("Invalid GPU constant rows");
  auto result=source;result.key_count=1;
  if(source.constant_rows.empty()){
   const auto stride=source.constants.size()/source.key_count;
   result.constants.assign(source.constants.begin()+key*stride,source.constants.begin()+(key+1)*stride);
  }else{
   const auto count=source.inputs.size();
   result.constant_rows.assign(source.constant_rows.begin()+key*count,source.constant_rows.begin()+(key+1)*count);
  }
  return result;
 }
 template<class Submit>
 std::vector<std::vector<Complex>> execute(std::span<const ConditionedComputeGraph> graphs,Submit submit)const{
  std::vector<std::vector<Complex>> result;result.reserve(graphs.size());
  for(std::size_t begin=0;begin<graphs.size();){
   if(!graphs[begin].optimizations.enabled("0097") && graphs[begin].key_count>1){
    std::vector<Complex> values;values.reserve(graphs[begin].key_count);
    for(std::size_t key=0;key<graphs[begin].key_count;++key){
     auto graph=single(graphs[begin],key);
     auto value=submit(std::span<const ConditionedComputeGraph>(&graph,1));values.push_back(value.front().front());
    }
    result.push_back(std::move(values));++begin;
   }else{
    auto end=begin+1;
    while(end<graphs.size() && (graphs[end].optimizations.enabled("0097") || graphs[end].key_count<=1))++end;
    auto values=submit(graphs.subspan(begin,end-begin));
    for(auto& value:values)result.push_back(std::move(value));
    begin=end;
   }
  }
  return result;
 }
};
}
