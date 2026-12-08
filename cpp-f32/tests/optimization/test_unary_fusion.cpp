#include "../../src/contraction/deferred/back/unary-fusion/command.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool value,std::source_location w=std::source_location::current()){if(!value)throw std::runtime_error("fusion check at line "+std::to_string(w.line()));}
Number oracle(const std::vector<AdaptiveFactor>& factors){Number total;for(unsigned key=0;key<16;++key){Number product=1;for(const auto& f:factors){Integer local=0;for(unsigned i=0;i<f.variables().size();++i)if((key>>f.variables()[i].convert_to<unsigned>())&1)local|=Integer(1)<<i;product=product*f.at(local);}total=total+product;}return total;}
int main(){try {
 const auto on=Policy{}.with("0158",true),off=on.with("0158",false);
 const std::vector<std::vector<std::size_t>> chain{{0},{1},{2}};const std::vector<std::size_t> roots{3},sizes{8,4,2,1};
 const auto fused=fusion_plan({1,chain,roots,sizes},on),separate=fusion_plan({1,chain,roots,sizes},off);
 check(fused.skip==std::vector<unsigned char>({1,0,0}));check(separate.skip==std::vector<unsigned char>({0,0,0}));
 check(fusion_plan({1,chain,{1,3},sizes},on).producer[1]==4);
 const std::vector<std::vector<std::size_t>> shared{{0},{1},{1}};check(fusion_plan({1,shared,roots,sizes},on).skip==separate.skip);
 check(fusion_plan({1,chain,roots,{16384,8192,4096,2048}},on).producer[1]==4);
 DenseKernel::Scopes scopes{{0,1},{0,2},{2,3}};std::vector<AdaptiveFactor> factors;
 for(unsigned i=0;i<scopes.size();++i){Factor f{scopes[i],{}};for(unsigned key=0;key<4;++key)f.entries.emplace(key,Number(Integer((Integer(1)<<200)+key+i)));factors.emplace_back(f);}
 const std::vector<DenseProgram::Step> steps{{0,{0,1},0},{1,{3},1},{2,{4,2},2},{3,{5},3}};
 const auto expected=oracle(factors);
 for(bool identities:{true,false,true})for(bool enabled:{false,true})for(bool cache:{false,true}) {
  const auto policy=Policy{}.with("0028",identities).with("0158",enabled).with("0155",cache);
  const auto program=DenseProgram::compile(scopes,steps,{6},65536,policy);check(bool(program));check(program->fused_steps()==(enabled?2:0));check(program->arena_cells()==(enabled?3:6));
  for(unsigned repeat=0;repeat<2;++repeat){const auto result=program->execute(factors,RepresentationPolicy{false,false,0,4,policy});check(bool(result) && result->front().at(0)==expected);}
  for(Real scale:{Real(1),Real(1e-30),Real(1e30),std::numeric_limits<Real>::denorm_min()}) {
   Factor f{{0,1,2,3},{}};Number sum=0;for(unsigned key=0;key<16;++key){Number value(Real(key+1)*scale);f.entries.emplace(key,value);sum=sum+value;}
   const std::vector<std::vector<AdaptiveFactor>> lanes(4,std::vector<AdaptiveFactor>{AdaptiveFactor(f)});
   ContractionPlan::FloatSession session(policy);ContractionPlan::FloatBatchStats stats;
   const auto result=ContractionPlan::floating_batch(lanes,1<<20,&session,&stats);check(bool(result));
   for(const auto& value:*result)check(std::abs((value-sum).complex().real)/std::max(std::abs(sum.real()),std::numeric_limits<Real>::min())<Real(2e-6));
   if(!enabled)check(stats.fused_steps==0 && stats.scaling_fallbacks==0);
   else if(scale==1)check(stats.fused_steps>0);else check(stats.scaling_fallbacks>0);
   const auto warm=ContractionPlan::floating_batch(lanes,1<<20,&session);check(warm==result);
  }
 }
 std::cout<<"unary fusion: dense and lane ON/OFF, exact oracle, intermediate arena, root/shared-use guards, scale fallback and policy combinations passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
