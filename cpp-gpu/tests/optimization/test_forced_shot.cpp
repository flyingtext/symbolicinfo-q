#include "carrier/carrier.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include <iostream>
using namespace carrier;using namespace carrier::optimization;
void check(bool v){if(!v)throw std::runtime_error("forced shot check failed");}
int main(){try {
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0089",enabled);ForcedShot proxy(policy);SampleResult result;
  check(!proxy.aggregate(result,10,false));proxy.remember(Integer(1)<<100);
  check(bool(proxy)==enabled);check(!proxy.aggregate(result,10,true));
  check(proxy.aggregate(result,10,false)==enabled);
  if(enabled)check(result.counts.at(Integer(1)<<100)==10);else check(result.counts.empty());
  auto carrier=Carrier::quantum(4,5).with_optimizations(policy);
  auto distribution=carrier.distribution();check(distribution.optimizations()==policy);
  ConditionalSampler sampler(distribution,Integer(7),0);
  auto cold=sampler.sample(100);check(cold.counts.at(5)==100);
  auto warm=sampler.sample(100);check(warm.counts.at(5)==100);
  if(enabled)check(warm.probability_queries==0);else check(warm.probability_queries>0);
  Integer callbacks=0;
  auto callback=sampler.sample(13,[&](const Integer& shot,const Integer& key){++callbacks;check(shot==callbacks && key==5);});
  check(callbacks==13 && callback.counts.at(5)==13);
  check(sampler.sample(0).counts.empty());bool rejected=false;try{sampler.sample(-1);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
  CarrierMap map(Layout::automatic());map.set(-7,1).set(5,3);
  auto weighted=Carrier({},map).with_optimizations(policy).distribution(WeightSemantics::nonnegative_weights);
  check(weighted.optimizations()==policy);check(weighted.conditioned(Predicate::every()).optimizations()==policy);
  auto off=Carrier({},map).with_optimizations(Policy{}.with("0089",false)).distribution(WeightSemantics::nonnegative_weights);
  check(ConditionalSampler(weighted,Integer(11)).sample(200).counts==ConditionalSampler(off,Integer(11)).sample(200).counts);
 }
 std::cout<<"forced shot: cache/bulk OFF, callback order, warm traversal, policy propagation and seeded mixed distribution passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
