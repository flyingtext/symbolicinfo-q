#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/numeric/number.hpp"
#include <memory>
#include <array>
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include <mutex>
#include <vector>
namespace carrier::optimization {
class TailMasses final : public StageAction<Semantic::distribution,Engine::sampling> {
 using Values=std::vector<Number>;
 mutable std::array<std::once_flag,2> once_;
 mutable std::array<std::shared_ptr<const Values>,2> cached_;
public:
 template<class Nodes,class Levels>
 std::shared_ptr<const Values> get(const Nodes& nodes,const Levels& levels,bool reuse=true, const Policy& policy={}) const {
  const NumberProduct product(policy);
  const auto slot=std::size_t(product.structural_identities());
  auto build=[&] {
   auto result=std::make_shared<Values>(nodes.size());
   for(std::size_t id=0;id<nodes.size();++id) {
    const auto& node=nodes[id];
    if(node.variable<0){(*result)[id]=node.value;continue;}
    const auto level=levels[id];
    auto child=[&](std::size_t c){return product((*result)[c],Number(Integer(1)<<(levels[c]-level-1)));};
    (*result)[id]=child(node.low)+child(node.high);
   }
   return result;
  };
  if(!reuse)return build();
  std::call_once(once_[slot],[&]{cached_[slot]=build();});return cached_[slot];
 }
};
}
