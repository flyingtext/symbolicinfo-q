#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "representation/deferred/middle/dd-apply-memo/proxy.hpp"
#include <vector>
namespace carrier::optimization {
class ReachableNodes final : public StageAction<Semantic::deferred,Engine::representation> {
 bool compact_;
public:
 explicit ReachableNodes(const Policy& policy):compact_(policy.enabled("0019")){}
 template<class Node>
 std::size_t execute(const std::vector<Node>& source,std::size_t root,std::vector<Node>& output) const {
  if(!compact_) {
   // Preserve arena addresses/slots. Retired axes must not enter later mass scans.
   std::vector<unsigned char> reachable(source.size());
   std::vector<std::size_t> pending{root};
   while (!pending.empty()) {
    const auto id = pending.back();
    pending.pop_back();
    if (reachable[id]) continue;
    reachable[id] = 1;
    const auto& node = source[id];
    if (node.variable >= 0) {
     pending.push_back(node.high);
     pending.push_back(node.low);
    }
   }
   output=source;
   for(std::size_t i=0;i<output.size();++i)if(!reachable[i])output[i]=Node{};
   return root;
  }
  output.clear();
  TransferMemo memo(source.size());
  std::vector<std::size_t> pending{root};
  while (!pending.empty()) {
   const auto id = pending.back();
   const auto& source_node = source[id];
   if (source_node.variable >= 0) {
    const auto low = memo.get(source_node.low);
    if (!low) {
     pending.push_back(source_node.low);
     continue;
    }
    const auto high = memo.get(source_node.high);
    if (!high) {
     pending.push_back(source_node.high);
     continue;
    }
    auto node = source_node;
    node.low = *low;
    node.high = *high;
    output.push_back(std::move(node));
   } else {
    output.push_back(source_node);
   }
   memo.put(id, output.size() - 1);
   pending.pop_back();
  }
  return *memo.get(root);
 }
};
}
