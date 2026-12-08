#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <map>
#include <set>
namespace carrier::optimization {
using RegionScope=std::set<Integer>;
using RegionIncidence=std::map<Integer,std::size_t>;
class RegionScopeStrategy : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 virtual void replace(RegionIncidence&,const RegionScope&,const RegionScope&,const RegionScope&) const=0;
 virtual bool rebuild_after_merge() const=0;
};
class IncrementalRegionScopes final : public RegionScopeStrategy {
public:
 void replace(RegionIncidence& incidence,const RegionScope& first,const RegionScope& second,const RegionScope& result) const override {
  for(const auto& v:first)if(--incidence.at(v)==0)incidence.erase(v);
  for(const auto& v:second)if(--incidence.at(v)==0)incidence.erase(v);
  for(const auto& v:result)++incidence[v];
 }
 bool rebuild_after_merge() const override{return false;}
};
class RebuiltRegionScopes final : public RegionScopeStrategy {
public:
 void replace(RegionIncidence&,const RegionScope&,const RegionScope&,const RegionScope&) const override {}
 bool rebuild_after_merge() const override{return true;}
};
inline const RegionScopeStrategy& region_scopes(const Policy& policy){
 static const IncrementalRegionScopes incremental;static const RebuiltRegionScopes rebuilt;
 return policy.enabled("0043")?static_cast<const RegionScopeStrategy&>(incremental):rebuilt;
}
}
