#include "../../src/contraction/distribution/back/conditioned-dependency-memo/proxy.hpp"
#include "../../src/contraction/distribution/back/active-boundary-cache/proxy.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("active boundary check failed");}
int main(){try{
 for(bool memo_enabled:{false,true}) for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0030",enabled).with("0029",memo_enabled);
  optimization::ActiveBoundaryCache<int,int> cache;unsigned built=0,shared=0;
  auto create=[&]{++built;return std::make_shared<const int>(7);};
  auto a=cache.get(1,policy,create,shared),b=cache.get(1,policy,create,shared);
  check((a==b)==enabled);check(built==(enabled?1:2));check(shared==(enabled?1:0));
  a.reset();b.reset();cache.get(1,policy,create,shared);check(built==(enabled?2:3));
  std::vector<AdaptiveFactor> factors;
  factors.emplace_back(Factor{{0,1},{{0,1},{1,2},{2,3},{3,4}}});
  factors.emplace_back(Factor{{1,2},{{0,2},{1,1},{2,4},{3,3}}});
  factors.emplace_back(Factor{{3},{{0,1},{1,2}}});
  ConditionalPlanCache plan(factors,{0,1,2,3},false,policy);
  ConditionalPlanCache projective(factors,{0,1,2,3},true,policy);
  auto weight=[](unsigned key){const unsigned first[]={1,2,3,4},second[]={2,1,4,3};return first[key&3]*second[(key>>1)&3]*(1+((key>>3)&1));};
  for(unsigned mask=0;mask<16;++mask)for(unsigned pattern=0;pattern<16;++pattern)if((pattern&mask)==pattern){
   unsigned mass=0;for(unsigned key=0;key<16;++key)if((key&mask)==pattern)mass+=weight(key);
   check(plan.mass(mask,pattern)==Number(mass));
   for(unsigned bit=0;bit<4;++bit){auto split=plan.split(mask,pattern,bit);unsigned expected[2]={};for(unsigned key=0;key<16;++key)if((key&mask)==pattern)expected[(key>>bit)&1]+=weight(key);check(split[0]==Number(expected[0]) && split[1]==Number(expected[1]));if(!(mask&(1u<<bit))){auto relative=projective.conditional_split(mask,pattern,bit);check(relative[0]*Number(expected[1])==relative[1]*Number(expected[0]));check(!(relative[0]+relative[1]).is_zero());}}
  }
  check((plan.stats().shared_boundaries>0)==enabled);check((plan.stats().hits>0)==memo_enabled);
 }
 {
  optimization::ActiveBoundaryCache<int,int> cache;auto policy=optimization::Policy{}.with("0030",true);unsigned shared=0;
  auto create=[] {return std::make_shared<const int>(1);};
  std::vector<std::shared_ptr<const int>> alive;for(int i=0;i<32768;++i)alive.push_back(cache.get(i,policy,create,shared));
  auto a=cache.get(32768,policy,create,shared),b=cache.get(32768,policy,create,shared);check(a!=b);
  alive.clear();auto c=cache.get(32769,policy,create,shared),d=cache.get(32769,policy,create,shared);check(c==d);
 }
 {
  optimization::ConditionedDependencyMemo memo;
  const AdaptiveFactor value(Factor{{},{{0,7}}});
  check(!memo.find(0,1,0));
  memo.store(0,1,0,value);
  check(memo.find(0,1,0)->at(0)==Number(7));
  check(memo.find(0,1,2).has_value());
  check(!memo.find(0,1,1));
  // Same shard, distinct nodes: 128 entries evict the oldest projected key.
  for(unsigned i=1;i<=128;++i)memo.store(i*32,0,0,value);
  check(!memo.find(0,1,0));
 }
 {
  // Keep bit 0 so elimination consumes the chain from its other end.
  // Independent roots also allow the chain to run on a pool worker.
  std::vector<AdaptiveFactor> factors;
  for(Integer q=0;q<1500;++q)
   factors.emplace_back(Factor{{q,q+1},{{0,1},{3,q==0?2:1}}});
  for(Integer q=1501;q<1513;++q)
   factors.emplace_back(Factor{{q},{{0,1},{1,1}}});
  std::vector<Integer> outputs{0};
  for(Integer q=1501;q<1513;++q) outputs.push_back(q);
  const Integer mask=(Integer(1)<<outputs.size())-2;
  ConditionalPlanCache deep(factors,outputs);
  const auto split=deep.split(mask,0,0);
  check(split[0]==Number(1));
  check(split[1]==Number(2));
  ConditionalPlanCache projective(std::move(factors),std::move(outputs),true);
  const auto branch=projective.conditional_split(mask,0,0);
  check(!branch[0].is_zero() && branch[1]==branch[0]*Number(2));
 }
 std::cout<<"active boundary: ownership, expired entries and all conditional masses/splits ON/OFF passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
