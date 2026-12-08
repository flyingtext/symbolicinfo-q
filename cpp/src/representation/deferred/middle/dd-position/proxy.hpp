#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>
namespace carrier::optimization {
class PositionTable final : public StageAction<Semantic::deferred,Engine::representation> {
 using Values=std::vector<std::size_t>;
 mutable std::once_flag once_;
 mutable std::shared_ptr<const Values> cached_;
public:
 template<class Scope,class Nodes>
 std::shared_ptr<const Values> get(const Scope& scope,const Nodes& nodes,const Policy& policy) const {
  auto build=[&] {
   auto result=std::make_shared<Values>(nodes.size(),scope.size());
   for(std::size_t id=0;id<nodes.size();++id)
    if(nodes[id].variable>=0)
     (*result)[id]=std::lower_bound(scope.begin(),scope.end(),nodes[id].variable)-scope.begin();
   return result;
  };
  if(!policy.enabled("0135"))return build();
  std::call_once(once_,[&]{cached_=build();});
  return cached_;
 }
};
}
