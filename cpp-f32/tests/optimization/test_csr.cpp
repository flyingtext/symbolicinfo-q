#include "../../src/contraction/deferred/back/csr-gather/strategy.hpp"
#include "carrier/contraction/deferred/back/grouped_gather_plan.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("CSR check at "+std::to_string(l.line()));}
int main(){try {
 for(bool exact:{false,true})for(bool overlap:{false,true}) {
  const Integer label=Integer(1)<<110;
  const std::vector<Integer> scope{label,label+1,label+2};
  const std::vector<Integer> output=overlap?std::vector<Integer>{label+1,label+2}:std::vector<Integer>{label+2,label+3};
  GatherSite site{0,{label,label+1},{overlap?Integer(label+1):Integer(label+3)},label+2,{0,1,0,1,1,0,1,0},{}};
  for(unsigned i=0;i<8;++i)site.weights.push_back(exact?Number(Integer((Integer(1)<<130)+i)):Number(Complex{Real(int(i)-3)/4,Real(i%3)/8}));
  site.weights[3]=0;
  std::vector<AdaptiveFactor> factors{AdaptiveFactor(Factor{{label},{{0,2},{1,3}}})};
  Factor expected{output,{}};
  for(unsigned key=0;key<8;++key){unsigned bond=key&3,wire=key>>2,idx=bond*2+wire,target=site.next[idx].convert_to<unsigned>();if(overlap && ((key>>1)&1)!=target)continue;unsigned out=overlap?target|(wire<<1):wire|(target<<1);auto value=site.weights[idx]*Number((key&1)?3:2);expected.entries[out]=expected.entries[out]+value;}
  for(bool identities:{true,false,true})for(bool enabled:{false,true}) {
   auto policy=Policy{}.with("0028",identities).with("0160",enabled);bool used=!enabled;

   auto result=gather_strategy(policy).execute({site,scope,output,factors,&used});check(used==enabled);
   AdaptiveFactor actual(result),reference(expected);for(unsigned out=0;out<4;++out)check(actual.at(out)==reference.at(out));
  }
 }
 // The existing size guard must retain the scatter fallback even when enabled.
 std::vector<Integer> wide;for(unsigned i=0;i<17;++i)wide.emplace_back(i);
 GatherSite large{0,{0},{},1,{0,0,0,0},{1,2,3,4}};
 const std::vector<Integer> empty;const std::vector<AdaptiveFactor> no_factors;
 bool used=true;auto fallback=CsrGather{}.execute({large,wide,empty,no_factors,&used});check(!used && fallback.entries.at(0)==Number(327680));
 // Exercise the parallel-output threshold, with an independent per-output sum.
 std::vector<Integer> parallel_scope,parallel_output;
 for(unsigned i=0;i<12;++i){parallel_scope.emplace_back(i);if(i)parallel_output.emplace_back(i);}
 used=false;auto parallel=CsrGather{}.execute({large,parallel_scope,parallel_output,no_factors,&used});check(used);
 auto sequential=ScatterGather{}.execute({large,parallel_scope,parallel_output,no_factors});
 for(unsigned out=0;out<2048;++out){const Number expected=4+2*(out&1);check(parallel.entries.at(out)==expected && sequential.entries.at(out)==expected);}
 TensorTrain train({TensorTrain::GatherCore{1,3,{0,2},{1,2}},TensorTrain::GatherCore{3,3,{2,0,1,2,0,1},{1,2,3,4,5,6}},TensorTrain::GatherCore{3,1,{0,0,0,0,0,0},{1,2,3,4,5,6}}});
 QuantumCircuit circuit(train);
 for(unsigned key=0;key<8;++key)for(bool enabled:{false,true}) {
  auto policy=Policy{}.with("0160",enabled);auto graph=FactorGraph::ket(circuit,key);GroupedGatherPlan::Stats stats;
  auto factors=GroupedGatherPlan::execute(graph,{},16,&stats,policy);check(stats.steps>0 && (stats.csr_steps>0)==enabled);
  auto value=FactorContraction(FactorGraph::from_factors(factors)).contracted().result();check(value==train.amplitude(key));
  check(FactorContraction(graph,RepresentationPolicy{.optimizations=policy}).contracted().result()==train.amplitude(key));
 }
 std::cout<<"CSR/scatter: high-bit labels, integer/complex oracle, collisions, overlap, zero weights, bound fallback and graph policy passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
