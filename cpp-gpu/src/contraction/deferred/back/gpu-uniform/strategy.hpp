#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
class GpuUniformLanes final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
public:
 explicit GpuUniformLanes(const Policy& policy):enabled_(policy.enabled("0098")){}
 bool enabled() const{return enabled_;}
 template<class Mask> bool uniform(const Mask& dependencies,bool varying) const{return enabled_ && dependencies==0 && !varying;}
 static std::size_t lanes(bool uniform,std::size_t active){return uniform?1:active;}
 template<class Modes,class Uniform,class Metadata>
 bool skip(std::size_t begin,std::size_t end,const Modes& modes,const Uniform& uniform,const Metadata& meta,
           std::size_t actions,std::size_t batch,std::size_t active) const {
  if(!enabled_)return false;
  for(auto node=begin;node<end;++node){
   if(modes[node]!=2)return false;
   for(std::size_t lane=0;lane<lanes(uniform[node],active);++lane)
    if((meta[actions+node*batch+lane]&1u)==0)return false;
  }
  return true;
 }
};
}
