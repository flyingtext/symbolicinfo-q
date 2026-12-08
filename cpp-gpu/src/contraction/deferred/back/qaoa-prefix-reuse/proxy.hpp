#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <optional>
namespace carrier::optimization {
// Owned by one parameter-search run; the returned Carrier is an immutable snapshot.
class QaoaPrefix final : public StageAction<Semantic::deferred,Engine::contraction> {
 std::size_t qubits_;Policy policy_;std::optional<Carrier> cached_;std::size_t builds_=0;
 Carrier build(){
  auto prefix=Carrier::quantum(Integer(qubits_)).with_optimizations(policy_).session();
  for(std::size_t q=0;q<qubits_;++q)prefix.gate("h",{Integer(q)});
  auto result=prefix.compile();++builds_;return result;
 }
public:
 QaoaPrefix(std::size_t qubits,Policy policy={}):qubits_(qubits),policy_(policy){if(policy_.enabled("0069"))cached_.emplace(build());}
 Carrier get(){return cached_?*cached_:build();}
 std::size_t preparations() const{return builds_;}
};
}
