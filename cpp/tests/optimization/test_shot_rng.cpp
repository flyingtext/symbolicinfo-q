#include "carrier/sampling/distribution/back/shot_random.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/carrier.hpp"
#include <iostream>
#include "../../examples/support/optimization/sampling_seed.hpp"
using namespace carrier;using namespace carrier::optimization;
void check(bool v){if(!v)throw std::runtime_error("shot RNG check failed");}
struct Environment {std::optional<std::string> previous;Environment(){if(auto p=std::getenv("CARRIER_SAMPLING_RNG"))previous=p;}~Environment(){if(previous)setenv("CARRIER_SAMPLING_RNG",previous->c_str(),1);else unsetenv("CARRIER_SAMPLING_RNG");}};
int main(){try {
 Environment restore;const ShotSeed seed{1,2,3,4};
 boost::random::seed_seq sequence(seed.begin(),seed.end());boost::random::mt19937 reference(sequence);
 ShotRandom legacy(seed,false);for(unsigned i=0;i<1000;++i)check(legacy()==reference());
 ShotRandom indexed(seed,true);
 for(auto expected:std::array<std::uint32_t,8>{11520u,0u,5927040u,70819200u,2031721883u,1637235492u,1287239034u,3734860849u})check(indexed()==expected);
 ShotRandom original(seed,true),collision(ShotSeed{0,2,2,4},true);
 bool differs=false;for(unsigned i=0;i<32;++i)differs|=original()!=collision();check(differs);
 ShotRandom zero(ShotSeed{},true);bool nonzero=false;for(unsigned i=0;i<32;++i)nonzero|=zero()!=0;check(nonzero);
 struct Words {unsigned index=0;std::uint32_t operator()(){return ++index;}} words;
 check(::optimization::sampling_seed(words)==((Integer(1)<<96)+(Integer(2)<<64)+(Integer(3)<<32)+4));
 check(words.index==4);

 unsetenv("CARRIER_SAMPLING_RNG");check(!ShotRandom::indexed_mode());
 for(const auto mode:{"legacy","indexed","invalid"}) {
  setenv("CARRIER_SAMPLING_RNG",mode,1);
  check(ShotRandom::indexed_mode(Policy{}.with("0059",true)));
  check(!ShotRandom::indexed_mode(Policy{}.with("0059",false)));
  if(std::string_view(mode)=="invalid"){bool rejected=false;try{ShotRandom::indexed_mode();}catch(const std::invalid_argument&){rejected=true;}check(rejected);}
  else check(ShotRandom::indexed_mode()==(std::string_view(mode)=="indexed"));
 }
 // Wide keys must survive both RNG modes; identical seeds replay exactly.
 for(bool mode:{false,true}) {
  CarrierMap wide(Layout::automatic());const Integer high=(Integer(1)<<80)+7;
  wide.set(0,1).set(high,1);
  auto distribution=Carrier({},wide).with_optimizations(Policy{}.with("0059",mode)).distribution(WeightSemantics::nonnegative_weights);
  const Integer seed128=(Integer(1)<<100)+19;
  ConditionalSampler a(distribution,seed128),b(distribution,seed128);
  auto counts=a.sample(128).counts;check(counts==b.sample(128).counts);
  check(counts.count(0) && counts.count(high));
 }
 CarrierMap map(Layout::automatic());map.set(-3,1).set(7,3);
 for(bool indexed_mode:{false,true}) {
  const auto policy=Policy{}.with("0059",indexed_mode);
  setenv("CARRIER_SAMPLING_RNG",indexed_mode?"legacy":"indexed",1);
  auto distribution=Carrier({},map).with_optimizations(policy).distribution(WeightSemantics::nonnegative_weights);
  ConditionalSampler explicit_sampler(distribution,Integer(19));
  setenv("CARRIER_SAMPLING_RNG",indexed_mode?"indexed":"legacy",1);
  auto inherited=Carrier({},map).distribution(WeightSemantics::nonnegative_weights);
  ConditionalSampler inherited_sampler(inherited,Integer(19));
  setenv("CARRIER_SAMPLING_RNG","invalid",1); // Both samplers already own their choice.
  check(explicit_sampler.sample(300).counts==inherited_sampler.sample(300).counts);
  check(explicit_sampler.sample(37).counts==inherited_sampler.sample(37).counts);
 }
 std::cout<<"shot RNG: original MT, indexed known answers, explicit/inherited precedence and sampler lifetime passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
