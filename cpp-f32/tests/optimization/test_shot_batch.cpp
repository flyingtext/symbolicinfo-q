#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/sampling/distribution/back/callback-free-shot-batch/strategy.hpp"
#include "carrier/carrier.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include <iostream>
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
using namespace carrier;using namespace carrier::optimization;
void check(bool value){if(!value)throw std::runtime_error("shot batch check failed");}
int main(){try {
 for(bool enabled:{false,true})for(bool first:{false,true})for(bool callback:{false,true})for(bool table:{false,true})for(std::size_t workers:{1,3,16}) {
  const auto& strategy=shot_batch(Policy{}.with("0058",enabled));
  const auto capacity=strategy.execute({workers,first,callback,table});
  check(capacity==(first && callback?1:workers*(enabled?(table?32:callback?1:8):1)));
 }
 for(bool enabled:{false,true}) {
  bool rejected=false;try{shot_batch(Policy{}.with("0058",enabled)).execute({0,false,false,false});}catch(const std::invalid_argument&){rejected=true;}check(rejected);
 }
 bool rejected=false;try{ExpandedShotBatch{}.execute({std::numeric_limits<std::size_t>::max(),false,false,true});}catch(const std::overflow_error&){rejected=true;}check(rejected);
 for(bool identities:{true,false,true})for(bool parallel:{true,false,true}) {
  const auto policy=Policy{}.with("0028",identities).with("0023",parallel);
  const auto circuit=QuantumCircuit(3).appended_many({Gate::h(0),Gate::h(1),Gate::cx(0,2)});
  AmplitudePlan plan(circuit,policy);
  const std::vector<Integer> keys{7,0,5,1,2,4,6,3,7,0};
  for(unsigned repeat=0;repeat<2;++repeat){
   const auto values=plan.evaluate_many(keys);check(values.size()==keys.size());
   for(unsigned i=0;i<keys.size();++i){
    const auto expected=(keys[i]==0 || keys[i]==2 || keys[i]==5 || keys[i]==7)?Number::decimal("0.5"):Number(0);
    const auto error=(values[i]-expected).complex();
    check(abs(error.real)<Real(0.00001) && abs(error.imag)<Real(0.00001));
   }
  }
 }

 for(unsigned seed:{0,7,42}) {
  std::vector<std::vector<Integer>> sequences;
  for(bool identities:{true,false,true}) {
   auto policy=Policy{}.with("0028",identities);
   auto session=Carrier::quantum(3).with_optimizations(policy).session();
   session.gate(Gate::h(0));session.gate(Gate::h(1));session.gate(Gate::cx(0,2));
   auto state=session.compile();ConditionalSampler sampler(state.distribution(),Integer(seed));
   auto average=state.distribution().expectation([](const Integer& key)->Number {
    if(key==0)return Complex{0,1};if(key==2)return Real(0);if(key==5)return Real(1);return Real(2);
   });
   auto error=(average-Number(Complex{Real(0.75),Real(0.25)})).complex();
   check(abs(error.real)<Real(0.00001) && abs(error.imag)<Real(0.00001));

   std::vector<Integer> sequence;
   auto samples=sampler.sample(257,[&](const Integer&,const Integer& key){
    check(key==0 || key==2 || key==5 || key==7);sequence.push_back(key);
   });
   check(samples.shots==257 && sequence.size()==257);sequences.push_back(std::move(sequence));
  }
  check(sequences[0]==sequences[1] && sequences[1]==sequences[2]);
 }
 CarrierMap map(Layout::automatic());map.set(-3,1).set(5,2).set(17,5);
 for(bool identities:{true,false,true}) {
  auto distribution=Carrier({},map).with_optimizations(Policy{}.with("0028",identities)).distribution(WeightSemantics::nonnegative_weights);
  auto average=distribution.expectation([](const Integer& key)->Number {if(key==-3)return Real(0);if(key==5)return Real(1);return Complex{0,1};});
  check(average==Number(Complex{Real(0.25),Real(0.625)}));
 }

 for(bool forced:{false,true})for(unsigned seed:{0,7,42}) {
  std::vector<std::map<Integer,Integer>> histograms;
  std::vector<std::vector<Integer>> sequences;
  for(bool parallel:{true,false,true})for(bool notifications:{false,true}) for(bool expanded:{false,true}) {
   const auto policy=Policy{}.with("0023",parallel).with("0053",notifications).with("0058",expanded).with("0089",forced);
   auto distribution=Carrier({},map).with_optimizations(policy).distribution(WeightSemantics::nonnegative_weights);
   ConditionalSampler sampler(distribution,Integer(seed));
   auto first=sampler.sample(17),second=sampler.sample(513);
   for(const auto& [key,count]:second.counts)first.counts[key]+=count;
   histograms.push_back(first.counts);
   std::vector<Integer> sequence;auto result=sampler.sample(57,[&](const Integer& count,const Integer& key){sequence.push_back(key);check(count==Integer(sequence.size()));});
   check(result.shots==57 && sequence.size()==57);sequences.push_back(sequence);
  }
  for(std::size_t i=1;i<histograms.size();++i){check(histograms[0]==histograms[i]);check(sequences[0]==sequences[i]);}
 }
 std::cout<<"shot batch: capacities, invalid/overflow bounds, seeded wave equivalence and callback order passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
