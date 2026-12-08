#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
#include <map>
#include <vector>
namespace carrier::optimization {
struct PointLayout {std::vector<std::size_t> outputs,mapping;std::size_t group_width=1;};
using PointStrategy=Strategy<Semantic::individual,Engine::contraction,const std::vector<Integer>&,PointLayout>;
class SharedPointTraversal final : public PointStrategy {
public:
 PointLayout execute(const std::vector<Integer>& keys) const override {
  PointLayout result;result.group_width=4;std::map<std::size_t,std::size_t> indices;
  for(const auto& key:keys){auto out=detail::index(key);auto [entry,inserted]=indices.try_emplace(out,result.outputs.size());if(inserted)result.outputs.push_back(out);result.mapping.push_back(entry->second);}
  return result;
 }
};
class SeparatePointTraversal final : public PointStrategy {
public:
 PointLayout execute(const std::vector<Integer>& keys) const override {
  PointLayout result;
  for(const auto& key:keys){result.mapping.push_back(result.outputs.size());result.outputs.push_back(detail::index(key));}
  return result;
 }
};
inline const PointStrategy& point_traversal(const Policy& policy){
 static const SharedPointTraversal shared;static const SeparatePointTraversal separate;
 return policy.enabled("0118")?static_cast<const PointStrategy&>(shared):separate;
}
}
