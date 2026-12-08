#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "contraction/deferred/back/gpu-program/strategy.hpp"
#include <cstdint>
#include <memory>
#include <vector>
namespace carrier::optimization {
class GpuMetadataScratch final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 struct Storage {
  std::vector<std::uint32_t> metadata,signature;
  std::vector<std::pair<std::uint32_t,std::uint32_t>> commands;
  bool fused=true;
  template<class Sizes,class Modes,class Uniform>
  const auto& blocks(const std::vector<std::uint32_t>& current,const Sizes& sizes,const Modes& modes,const Uniform& uniform,const Policy& policy={}){
   const GpuProgram program(policy);
   if(signature!=current || commands.empty() || fused!=program.enabled()){
    program.blocks(commands,sizes,modes,uniform);
    fused=program.enabled();
    signature=current;
   }
   return commands;
  }
 };
 std::shared_ptr<Storage> acquire(const Policy& policy){
  if(!policy.enabled("0067"))return std::make_shared<Storage>();
  if(!retained_)retained_=std::make_shared<Storage>();
  return retained_;
 }
private:
 std::shared_ptr<Storage> retained_;
};
}
