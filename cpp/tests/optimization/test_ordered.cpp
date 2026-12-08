#include "../../src/contraction/deferred/back/ordered-gather/strategy.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("ordered gather check at "+std::to_string(l.line()));}
bool same(const std::vector<Factor>& a,const std::vector<Factor>& b){return a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin(),[](const auto& x,const auto& y){return x.variables==y.variables && x.entries==y.entries && x.spectrum==y.spectrum;});}
int main(){try {
 for(bool direct:{true,false,true})for(bool enabled:{true,false,true})for(bool dense:{false,true}) {
  auto policy=Policy{}.with("0024",direct).with("0028",enabled);
  std::vector<TensorTrain::Core> cores;
  if(dense)cores.emplace_back(TensorTrain::DenseCore{1,1,{Number(Real(1)),Number(Complex(0,1))}});
  else cores.emplace_back(TensorTrain::GatherCore{1,1,{0,0},{Number(Real(1)),Number(Complex(0,1))}});
  cores.emplace_back(TensorTrain::GatherCore{1,1,{0,0},{Number(Real(2)),Number(Real(0))}});
  TensorTrain numeric(std::move(cores));
  for(unsigned key=0;key<4;++key)check(numeric.amplitude(key,policy)==(key>=2?Number(0):(key==0?Number(Real(2)):Number(Complex(0,2)))));
  for(unsigned mask=0;mask<4;++mask)for(unsigned pattern=0;pattern<4;++pattern)if((pattern&mask)==pattern) {
   unsigned expected=0;for(unsigned key=0;key<2;++key)if((key&mask)==pattern)expected+=4;
   check(numeric.mass(mask,pattern,policy)==Number(expected));
  }
 }

 for(bool direct:{true,false,true}) {
  const auto policy=Policy{}.with("0024",direct);
  const Integer key=(Integer(1)<<130)|(Integer(1)<<64)|1;
  const auto basis=TensorTrain::basis(131,key,policy);
  check(basis.amplitude(key,policy)==Number(1));
  check(basis.amplitude(key^1,policy)==Number(0));
  check(basis.mass(0,0,policy)==Number(1));
  for(unsigned q:{0,1,63,64,65,129,130}) {
   const Integer mask=Integer(1)<<q;
   check(basis.mass(mask,key&mask,policy)==Number(1));
   check(basis.mass(mask,(key&mask)^mask,policy)==Number(0));
  }
 }

 TensorTrain train({TensorTrain::GatherCore{1,3,{0,2},{1,2}},TensorTrain::GatherCore{3,3,{2,0,1,2,0,1},{1,2,3,4,5,6}},TensorTrain::GatherCore{3,1,{0,0,0,0,0,0},{1,2,3,4,5,6}}});
 for(bool compressed:{true,false,true}) {
  const auto policy=Policy{}.with("0017",compressed);
  bool exhausted=false;
  try{(void)DecisionDiagram::from_train(train,0,policy);}catch(const ConversionLimit&){exhausted=true;}
  check(exhausted);
  const auto dd=DecisionDiagram::from_train(train,100000,policy);
  for(unsigned key=0;key<8;++key)check(dd.at(key)==train.amplitude(key,policy));
  for(unsigned mask=0;mask<8;++mask)for(unsigned pattern=0;pattern<8;++pattern)if((pattern&mask)==pattern){
   Number expected;for(unsigned key=0;key<8;++key)if((key&mask)==pattern)expected=expected+train.amplitude(key,policy);
   check(dd.contract(mask,pattern)==expected);
  }

  const auto graph=FactorGraph::ket_open(QuantumCircuit(train),policy);
  check(graph.factors().size()==(compressed?3u:1u));check(graph.gathers().empty()!=compressed);
  for(unsigned key=0;key<8;++key)check(FactorContraction(graph,RepresentationPolicy{.optimizations=policy}).with_observations(graph.observations({Predicate::subcube(7,key)})).contracted().result()==train.amplitude(key,policy));
 }
 for(bool compressed:{true,false,true}) {
  const auto policy=Policy{}.with("0017",compressed);
  const TensorTrain complex_train({TensorTrain::DenseCore{1,1,{1,Number(Complex{0,1})}},TensorTrain::GatherCore{1,1,{0,0},{2,3}}});
  const QuantumCircuit source(complex_train);
  const std::vector<Number> expected{2,Number(Complex{0,2}),3,Number(Complex{0,3})};
  const std::vector<Integer> keys{3,0,2,1,3,0};
  const auto amplitudes=AmplitudePlan(source,policy).evaluate_many(keys);
  for(unsigned i=0;i<keys.size();++i)check(amplitudes[i]==expected[keys[i].convert_to<unsigned>()]);
#ifndef CARRIER_TEST_CSR
  const auto batch=AmplitudeEvaluator::evaluate_many(source,keys,policy);check(batch==amplitudes);
#endif
  for(unsigned mask=0;mask<4;++mask)for(unsigned pattern=0;pattern<4;++pattern)if((pattern&mask)==pattern){
   unsigned mass=0;for(unsigned key=0;key<4;++key)if((key&mask)==pattern)mass+=key<2?4:9;
   check(FactorContraction::mass(source,{Predicate::subcube(mask,pattern)},policy)==Real(mass));
  }
 }
 {
  const auto large=TensorTrain::basis(131,Integer(1)<<130);
  const auto on=Policy{}.with("0017",true),off=on.with("0017",false);
  bool exhausted=false;
  try{(void)DecisionDiagram::from_train(large,100000,off);}catch(const ConversionLimit&){exhausted=true;}
  check(exhausted);
  const auto compressed=DecisionDiagram::from_train(large,100000,on);
  check(compressed.at(Integer(1)<<130)==Number(1));
  check(compressed.at(0)==Number(0));
 }
 QuantumCircuit circuit(train);Number norm;for(unsigned key=0;key<8;++key){auto v=train.amplitude(key);norm=norm+v*v;}
 for(bool direct:{true,false,true})for(bool identities:{true,false,true})for(bool enabled:{false,true})for(bool csr:{false,true}) {
  auto policy=Policy{}.with("0024",direct).with("0028",identities).with("0077",enabled);
#ifdef CARRIER_TEST_CSR
  policy=policy.with("0160",csr);
#else
  (void)csr;
#endif
  check((dynamic_cast<const WholeBondGather*>(&ordered_gather(policy))!=nullptr)==enabled);
  for(unsigned key=0;key<8;++key){const auto graph=FactorGraph::ket(circuit,key);GroupedGatherPlan::Stats stats;
   auto factors=GroupedGatherPlan::execute(graph,{},16,&stats,policy);check((stats.steps>0)==enabled);
#ifdef CARRIER_TEST_CSR
   check((stats.csr_steps>0)==(enabled && csr));
#endif
   if(!enabled)check(same(factors,graph.factors()));
   const auto reference=train.amplitude(key);
   check(FactorContraction(FactorGraph::from_factors(factors),RepresentationPolicy{.optimizations=policy}).contracted().result()==reference);
   check(FactorContraction(graph,RepresentationPolicy{.optimizations=policy}).contracted().result()==reference);
   std::set<Integer> retained;for(const auto& site:graph.gathers())retained.insert(site.input.begin(),site.input.end());
   check(same(GroupedGatherPlan::execute(graph,retained,16,&stats,policy),graph.factors()) && stats.steps==0);
   check(same(GroupedGatherPlan::execute(graph,{},0,&stats,policy),graph.factors()) && stats.steps==0);
  }
  const auto born=FactorGraph::born(circuit);GroupedGatherPlan::Stats stats;
  const auto factors=GroupedGatherPlan::execute(born,{},16,&stats,policy);check((stats.steps>0)==enabled);
  check(FactorContraction(FactorGraph::from_factors(factors),RepresentationPolicy{.optimizations=policy}).contracted().result()==norm);
  check(FactorContraction(born,RepresentationPolicy{.optimizations=policy}).contracted().result()==norm);
 }
 // Coefficients remain arbitrary-precision in both execution paths.
 TensorTrain huge({TensorTrain::GatherCore{1,2,{0,1},{Number(Integer(1)<<130),3}},TensorTrain::GatherCore{2,1,{0,0,0,0},{2,3,4,5}}});
 for(bool enabled:{false,true})for(unsigned key=0;key<4;++key){auto policy=Policy{}.with("0077",enabled);check(FactorContraction(FactorGraph::ket(QuantumCircuit(huge),key),RepresentationPolicy{false,false,0,4,policy}).contracted().result()==huge.amplitude(key));}
 std::cout<<"whole-bond/preserved factors: ket and Born oracle, original tables, retained bonds, budget, CSR independence and large integers passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
