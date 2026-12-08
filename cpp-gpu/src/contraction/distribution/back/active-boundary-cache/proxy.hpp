#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <map>
#include <memory>
namespace carrier::optimization {
// The owning topology lock serializes access; entries never extend node lifetime.
template<class Signature,class Node>
class ActiveBoundaryCache final : public StageAction<Semantic::distribution,Engine::contraction> {
 std::map<Signature,std::weak_ptr<const Node>> entries_;
public:
 template<class Factory,class Counter>
 std::shared_ptr<const Node> get(Signature signature,const Policy& policy,Factory&& create,Counter& shared) {
  if(!policy.enabled("0030"))return create();
  if(auto it=entries_.find(signature);it!=entries_.end())if(auto result=it->second.lock()){++shared;return result;}
  auto result=create();
  if(entries_.size()>=32768)std::erase_if(entries_,[](const auto& entry){return entry.second.expired();});
  if(entries_.size()<32768)entries_[std::move(signature)]=result;
  return result;
 }
};
}
