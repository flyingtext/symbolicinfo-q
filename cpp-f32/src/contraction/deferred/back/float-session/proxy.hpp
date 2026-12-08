#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <memory>
#include <algorithm>
namespace carrier::optimization {
class FloatSessionReuse final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
public:
 explicit FloatSessionReuse(const Policy& policy):enabled_(policy.enabled("0082")){}
 template<class Program,class Match> std::pair<std::shared_ptr<Program>,bool> acquire(const std::shared_ptr<void>& stored,Match&& matches) const {
  auto prepared=enabled_?std::static_pointer_cast<Program>(stored):nullptr;
  const bool reused=prepared && matches(*prepared);if(!reused)prepared=std::make_shared<Program>();return {std::move(prepared),reused};
 }
 template<class Program> void publish(std::shared_ptr<void>& stored,const std::shared_ptr<Program>& prepared) const {if(enabled_)stored=prepared;}
 template<class Program,class Constants> void invalidate(Program& prepared,const Constants& constants) const {
  Integer changed=0;
  for(std::size_t i=0;i<constants.size();++i)if(i>=prepared.constants.size() || constants[i]!=prepared.constants[i])changed|=Integer(1)<<i;
  prepared.constants=constants;
  for(auto& worker:prepared.workers)for(std::size_t node=0;node<worker.cache.size();++node)if((prepared.dependencies[node]&changed)!=0){worker.cache[node].assignment=-1;std::fill(worker.cache[node].valid.begin(),worker.cache[node].valid.end(),0);}
 }
};
}
