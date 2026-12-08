#pragma once
#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <numeric>
#include <vector>
namespace carrier::optimization {
class ConditioningSchedule final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool gray_;
 NumericBitOperations bits_;
public:
 explicit ConditioningSchedule(const Policy& policy):gray_(policy.enabled("0031")),bits_(policy){}
 bool gray() const{return gray_;}
 template<class Index> Index ordinal(Index value) const {
  if(gray_)return Index(value^(value>>1));
  return value;
 }
 std::vector<std::size_t> order(const std::vector<Integer>& costs) const {
  std::vector<std::size_t> result(costs.size());std::iota(result.begin(),result.end(),0);
  if(gray_)std::stable_sort(result.begin(),result.end(),[&](auto a,auto b){return costs[a]<costs[b];});
  return result;
 }
 template<class Scopes> std::vector<std::size_t> order(const Scopes& dependencies,const Scopes& scopes,const std::vector<Integer>& cuts) const {
  std::vector<Integer> costs(cuts.size());
  if(gray_)for(std::size_t bit=0;bit<cuts.size();++bit)for(std::size_t node=0;node<dependencies.size();++node)
   if(std::binary_search(dependencies[node].begin(),dependencies[node].end(),cuts[bit]))costs[bit]+=Integer(1)<<scopes[node].size();
  return order(costs);
 }
 Integer assignment(const Integer& index,const std::vector<std::size_t>& order) const {
  const Integer value=ordinal(index);
  if(std::is_sorted(order.begin(),order.end()))return value;
  Integer result=0;
  for(std::size_t bit=0;bit<order.size();++bit)if(bits_.test(value,bit))bits_.set(result,order[bit]);
  return result;
 }
 static std::pair<Integer,Integer> range(const Integer& count,std::size_t worker,std::size_t workers) {
  return {Integer(count*worker/workers),Integer(count*(worker+1)/workers)};
 }
 Integer visits(const Integer& dependencies,const std::vector<std::size_t>& order,const Integer& chunk) const {
  Integer result=1;
  for(std::size_t pos=0;pos<order.size();++pos)if(bits_.test(dependencies,order[pos])){
   const auto shift=pos+(gray_?1:0);
   result+=(chunk+(Integer(1)<<shift)-1)>>shift;
  }
  return std::min(result,chunk);
 }
};
}
