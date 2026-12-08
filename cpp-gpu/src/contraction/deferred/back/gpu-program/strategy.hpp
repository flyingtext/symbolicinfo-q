#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstdint>
#include <utility>
#include <vector>
namespace carrier::optimization {
class GpuProgram final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
public:
 explicit GpuProgram(const Policy& policy):enabled_(policy.enabled("0091")){}
 bool enabled()const noexcept{return enabled_;}
 template<class Sizes,class Modes,class Uniform>
 void blocks(std::vector<std::pair<std::uint32_t,std::uint32_t>>& result,const Sizes& sizes,const Modes& modes,const Uniform& uniform)const{
  result.clear();
  for(std::uint32_t begin=0;begin<sizes.size();){
   auto end=begin+1;
   // Shared memo producers need a separate pass unless only one lane writes.
   if(enabled_ && sizes[begin]<=128 && (modes[begin]!=2 || uniform[begin]))
    while(end<sizes.size() && sizes[end]<=128 && uniform[end]==uniform[begin] && (modes[end]!=2 || uniform[end]))++end;
   result.emplace_back(begin,end);begin=end;
  }
 }
};
}
