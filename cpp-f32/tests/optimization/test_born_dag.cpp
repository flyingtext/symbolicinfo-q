#include "../../src/sampling/distribution/back/sampling-direct-dd/strategy.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/representation/distribution/middle/decision_sampling_dag.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/carrier.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/distribution/back/decision_mass_plan.hpp"
#include "carrier/contraction/distribution/back/conditional_plan_cache.hpp"
#include <iostream>
#include <stdexcept>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("Born DAG check failed");}
void near(Number a,Number b){using std::abs;check(abs((a-b).real())<=Real(1024)*std::numeric_limits<Real>::epsilon()*(1+abs(b.real())));}
int main(){try{
 const Integer a=Integer(1)<<140,b=a+3,c=a+9,d=a+17;
 const std::vector<Integer> outputs{c,a,d,b};
 const std::vector<AdaptiveFactor> factors{AdaptiveFactor(Factor{{a,b},{{0,Number(Real(1))},{1,Number(Real(2))},{2,Number(Real(4))},{3,Number(Real(8))}}}),AdaptiveFactor(Factor{{d,c},{{0,Number(Real(3))},{1,Number(Real(5))},{2,Number(Real(7))},{3,Number(Real(11))}}})};
 // Independent physical-bit enumeration, deliberately unrelated to DD ordering.
 auto oracle=[](unsigned mask,unsigned pattern){Number sum=0;const int x[]{1,2,4,8},y[]{3,5,7,11};for(unsigned k=0;k<16;++k)if((k&mask)==pattern)sum=sum+Number(x[((k>>1)&1)|(((k>>3)&1)<<1)]*y[((k>>2)&1)|((k&1)<<1)]);return sum;};
 for(bool numeric_bits:{true,false,true})for(bool identities:{true,false,true})for(bool index:{false,true})for(bool enabled:{false,true}){
  const auto policy=optimization::Policy{}.with("0024",numeric_bits).with("0028",identities).with("0001",index).with("0087",enabled);
  auto plan=DecisionMassPlan::compile(factors,outputs,16384,policy);
  check(bool(plan)==enabled);
  ConditionalPlanCache fallback(factors,outputs,false,policy);
  for(unsigned mask=0;mask<16;++mask)for(unsigned pattern=0;pattern<16;++pattern){
   const auto expected=oracle(mask,pattern);
   near(plan?plan->mass(mask,pattern):fallback.mass(mask,pattern),expected);
   if(!plan || (pattern&mask)!=pattern)continue;
   for(unsigned bit=0;bit<4;++bit)if(!(mask&(1u<<bit))){
    auto split=plan->conditional_split(mask,pattern,bit);
    auto zero=oracle(mask|(1u<<bit),pattern),one=oracle(mask|(1u<<bit),pattern|(1u<<bit));
    near(split[0]/(split[0]+split[1]),zero/(zero+one));
   }
  }
 }
 check(!DecisionMassPlan::compile(factors,outputs,23));
 check(bool(DecisionMassPlan::compile(factors,outputs,24)));
 check(!DecisionMassPlan::compile(factors,{c,a,d}));
 check(!DecisionMassPlan::compile(factors,{c,a,d,a}));
 auto overlap=factors;overlap.push_back(factors[0]);check(!DecisionMassPlan::compile(overlap,outputs));

 {
  std::vector<AdaptiveFactor> wide;std::vector<Integer> physical;
  for(unsigned q=0;q<70;++q){const Integer label=(Integer(1)<<140)+q;physical.push_back(label);wide.emplace_back(Factor{{label},{{0,1},{1,q==0?3:1}}});}
  std::reverse(physical.begin(),physical.end());
  const Integer mask=Integer(1)<<68,pattern=mask;
  for(bool direct:{false,true}) {
   const auto policy=optimization::Policy{}.with("0020",direct);
   const auto plan=DecisionMassPlan::compile(wide,physical,16384,policy);check(bool(plan));
   ConditionalPlanCache fallback(wide,physical,true,policy);
   for(std::size_t bit:{0,35,69}) {
    auto split=optimization::DirectDecisionBranch{}.execute({&*plan,mask,pattern,bit,policy});
    check(bool(split)==direct);
    const auto values=split?*split:fallback.conditional_split(mask,pattern,bit);
    near(values[0]/(values[0]+values[1]),Number(bit==69?Real(0.25):Real(0.5)));
   }
   const auto rejected=DecisionMassPlan::compile(wide,physical,0,policy);check(!rejected);
   check(!optimization::DirectDecisionBranch{}.execute({nullptr,mask,pattern,69,policy}));
   const auto values=fallback.conditional_split(mask,pattern,69);
   near(values[0]/(values[0]+values[1]),Number(Real(0.25)));
  }
 }
 // Initial TT prevents the product-state shortcut; a gate prevents the bare-TT shortcut.
 std::vector<TensorTrain::Core> cores(3,TensorTrain::DenseCore{1,1,{1,2}});
 auto circuit=QuantumCircuit(TensorTrain(cores)).appended(Gate::x(0));
 for(bool direct:{false,true})for(bool enabled:{false,true}) {
  auto policy=optimization::Policy{}.with("0020",direct).with("0087",enabled);
  ProbabilityContraction probability(circuit,{},policy);
  auto session=Carrier::quantum(TensorTrain(cores)).with_optimizations(policy).session();
  session.gate(Gate::x(0));auto snapshot=session.compile();
  check(snapshot.optimizations()==policy);
  auto distribution=snapshot.distribution();
  for(unsigned key=0;key<8;++key){
   unsigned expected=1;for(unsigned bit=0;bit<3;++bit)if(((key^1)>>bit)&1)expected*=4;
   near(Number(probability.mass(Predicate::subcube(7,key))),Number(expected));
   near(Number(distribution.marginal(7,key)),Number(Real(expected)/Real(125)));
  }
  check((probability.decision_nodes()>0)==enabled);
  const auto split=probability.conditional_split(Predicate::every(),0);
  near(Number(split[0]/(split[0]+split[1])),Number(Real(4)/5));
  check((probability.query_stats().misses>0)==(!direct || !enabled));
 }
 for(unsigned seed:{0,29,123}) {
  std::vector<std::map<Integer,Integer>> histograms;
  std::vector<std::vector<Integer>> sequences;
  for(bool direct:{true,false,true}) {
   auto policy=optimization::Policy{}.with("0020",direct);
   auto session=Carrier::quantum(TensorTrain(cores)).with_optimizations(policy).session();
   session.gate(Gate::x(0));const auto distribution=session.compile().distribution();
   ConditionalSampler sampler(distribution,Integer(seed));
   const auto sampled=sampler.sample(513);check(sampled.shots==513);histograms.push_back(sampled.counts);
   check((distribution.contraction_statistics().at("node_evaluations")>0)==!direct);
   std::vector<Integer> sequence;
   const auto callback=sampler.sample(73,[&](const Integer& count,const Integer& key){sequence.push_back(key);check(count==Integer(sequence.size()));});
   check(callback.shots==73 && sequence.size()==73);sequences.push_back(sequence);
  }
  check(histograms[0]==histograms[1] && histograms[0]==histograms[2]);
  check(sequences[0]==sequences[1] && sequences[0]==sequences[2]);
 }

 Factor amplitudes;amplitudes.variables={0,1,2};
 for(unsigned key=0;key<8;++key)amplitudes.entries.emplace(key,Number(key+1));
 auto dd=DecisionDiagram::from_sparse(amplitudes);
 for(bool direct:{true,false,true})for(bool enabled:{false,true}) {
  auto dag=DecisionSamplingDag::compile(dd,65536,optimization::Policy{}.with("0024",direct).with("0087",enabled));
  check(dag->ordered()==enabled);
  for(unsigned key=0;key<8;++key){
   auto node=dag->root();Integer mask=0,pattern=0;
   for(int bit=2;bit>=0;--bit){
    unsigned zero=0,total=0;
    for(unsigned k=0;k<8;++k)if((Integer(k)&mask)==pattern){total+=(k+1)*(k+1);if(!(k&(1u<<bit)))zero+=(k+1)*(k+1);}
    const Real expected=Real(zero)/Real(total);
    near(Number(dag->probability_zero(bit,mask,pattern)),Number(expected));
    if(enabled){auto step=dag->step(bit,node);near(Number(step.probability),Number(expected));node=(key&(1u<<bit))?step.high:step.low;}
    mask|=Integer(1)<<bit;if(key&(1u<<bit))pattern|=Integer(1)<<bit;
   }
  }
 }
 check(!DecisionSamplingDag::compile(dd,0)->ordered());
 std::cout<<"Born DAG: wide IDs, reordered outputs, exhaustive masses, split ratios, OFF contraction and budget boundaries passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
