#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include "carrier/sampling/distribution/back/sampling-table/strategy.hpp"
#include "carrier/sampling/distribution/back/sampling-table-policy/strategy.hpp"
#include "carrier/sampling/distribution/back/prefix-request-batch/proxy.hpp"
#include "carrier/carrier.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_table.hpp"
#ifdef CARRIER_PREFIX_GPU
#include "carrier/common/execution/compute_backend.hpp"
#endif
#include <iostream>
#include <bit>
using namespace carrier;using namespace carrier::optimization;
void check(bool v){if(!v)throw std::runtime_error("prefix batch check failed");}
int main(){try {
#ifdef CARRIER_PREFIX_GPU
 ComputeExecutor::select(ComputeBackend::cpu);
#endif
 for(bool heuristic:{false,true})for(std::size_t qubits:{0,63,64,65,100})for(bool callback:{false,true})
  for(const Integer& shots:std::vector<Integer>{0,1,255,256,257,Integer(1)<<150})
   check(sampling_table_policy(Policy{}.with("0061",heuristic)).execute({qubits,shots,callback})==(!heuristic || qubits>64 || (!callback && shots>=256)));
 for(bool grouped:{false,true}) {
  PrefixRequests<Integer> proxy(Policy{}.with("0060",grouped));unsigned calls=0;
  for(Integer key:std::vector<Integer>{0,Integer(1)<<100,0,(Integer(1)<<100)+1,Integer(1)<<100})
   check(proxy.get(key,[&](const Integer& x){++calls;return Integer(x+7);})==key+7);
  check(calls==(grouped?3:5));check(proxy.size()==(grouped?3:0));
  PrefixRequests<Integer> fresh(Policy{}.with("0060",grouped));check(fresh.get(0,[](const Integer&){return Integer(99);})==99);
 }
 {
  auto table=DecisionSamplingTable::from_masses({0,1,1,0,1,0,0,0});check(bool(table));
  std::vector<ShotSeed> seeds(33,ShotSeed{1,2,3,4});
  std::vector<Integer> keys(33,7);std::vector<unsigned char> deterministic(33,1);
  auto no_draw=+[](ShotRandom&)->Real{throw std::runtime_error("deterministic table consumed RNG");};
  const auto off=Policy{}.with("0088",false);
  check(!table_lanes(off).execute({*table,seeds,keys,deterministic,false,no_draw,off}));
  for(const auto& key:keys)check(key==7);
  std::fill(keys.begin(),keys.end(),Integer(0));const auto on=Policy{}.with("0088",true);
  check(table_lanes(on).execute({*table,seeds,keys,deterministic,false,no_draw,on}));
  for(std::size_t i=0;i<keys.size();++i)check(keys[i]==0 && deterministic[i]);
 }
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0165",enabled);
  Factor weights{{0},{{0,1},{1,3}}};
  auto table=DecisionSamplingTable::compile({{weights,{0}}},1,policy);check(bool(table)==enabled);
  if(table)check(table->branch(0,0).probability==Real(0.25));
  auto plan=DecisionMassPlan::compile({AdaptiveFactor(weights)},{0},16384,policy);check(bool(plan));
  check(bool(plan->sampling_table())==enabled);check(plan->mass(0,0)==Number(4));
  check(plan->mass(1,0)==Number(1));check(plan->mass(1,1)==Number(3));
 }
 for(bool direct:{true,false,true}) {
  const auto policy=Policy{}.with("0024",direct);
  Factor weights{{0,1},{{0,1},{1,3},{2,2},{3,6}}};
  const auto table=DecisionSamplingTable::compile({{weights,{1,0}}},2,policy);
  check(bool(table));check(table->branch(1,0).probability==Real(0.25));
  for(Integer prefix:{Integer(0),Integer(2)})check(std::abs(table->branch(0,prefix).probability-Real(1)/3)<Real(1e-6));
  const auto ones=DecisionSamplingTable::from_masses({0,1,0,1,0,0,0,1},policy);
  check(bool(ones));std::vector<ShotSeed> seeds(33,ShotSeed{1,2,3,4});
  std::vector<Integer> keys(33,0);std::vector<unsigned char> deterministic(33,1);
  const auto lanes=policy.with("0088",true);
  auto no_draw=+[](ShotRandom&)->Real{throw std::runtime_error("deterministic table consumed RNG");};
  check(table_lanes(lanes).execute({*ones,seeds,keys,deterministic,false,no_draw,lanes}));
  for(std::size_t i=0;i<keys.size();++i)check(keys[i]==3 && deterministic[i]);
  const auto train=TensorTrain::basis(65,Integer(1)<<64,policy);
  const auto prepared=DecisionSamplingTable::from_train(train,policy);check(bool(prepared));
  check(prepared->branch(64,0).probability==0);check(prepared->branch(0,Integer(1)<<64).probability==1);
 }
 std::vector<TensorTrain::Core> cores;for(unsigned i=0;i<4;++i)cores.emplace_back(TensorTrain::DenseCore{1,1,{1,2}});
 std::vector<std::map<Integer,Integer>> initial_counts;
 for(bool compressed:{true,false,true}) {
  const auto policy=Policy{}.with("0017",compressed);
  const TensorTrain train(cores);
  check(bool(DecisionSamplingTable::from_train(train,policy))==compressed);
  auto distribution=Carrier::quantum(train).with_optimizations(policy).distribution();
  for(unsigned key=0;key<16;++key){
   const Real expected=Real(Integer(1)<<(2*std::popcount(key)))/Real(625);
   using std::abs;check(abs(distribution.marginal(15,key)-expected)<Real(1e-5));
  }
  ConditionalSampler sampler(distribution,Integer(29));initial_counts.push_back(sampler.sample(257).counts);
 }
 check(initial_counts[0]==initial_counts[1] && initial_counts[0]==initial_counts[2]);
 for(bool indexed:{false,true})for(bool expanded:{false,true}) {
  std::vector<std::map<Integer,Integer>> histograms;
  std::vector<std::vector<Integer>> sequences;
  for(bool notifications:{false,true})for(bool components:{false,true})for(bool lanes:{false,true})for(bool heuristic:{false,true})for(bool grouped:{false,true}) {
   const auto policy=Policy{}.with("0053",notifications).with("0165",components).with("0088",lanes).with("0061",heuristic).with("0060",grouped).with("0059",indexed).with("0058",expanded);
   auto distribution=Carrier::quantum(TensorTrain(cores)).with_optimizations(policy).distribution();
   check(bool(distribution.sampling_table())==(lanes && components));
   ConditionalSampler sampler(distribution,Integer(29));
   auto result=sampler.sample(1025);check(result.shots==1025);histograms.push_back(result.counts);
   std::vector<Integer> sequence;auto callback=sampler.sample(73,[&](const Integer& shot,const Integer& key){sequence.push_back(key);check(shot==Integer(sequence.size()));});
   check(callback.shots==73);sequences.push_back(sequence);
  }
  for(std::size_t i=1;i<histograms.size();++i){check(histograms[0]==histograms[i]);check(sequences[0]==sequences[i]);}
 }
 std::cout<<"prefix requests: exact large-key reuse counts, OFF no storage, scope isolation and real table seeded sampling passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
