#include "../../src/contraction/individual/back/batch-input-share/proxy.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location l=std::source_location::current()){if(!v)throw std::runtime_error("batch share check at "+std::to_string(l.line()));}
Number oracle(const std::vector<AdaptiveFactor>& row){Number sum;for(unsigned k=0;k<8;++k)sum=sum+row[0].at(k)*row[1].at(k);return sum;}
int main(){try {
 for(bool enabled:{false,true})for(unsigned lanes:{4,8,16}) {
  auto policy=Policy{}.with("0169",enabled);ContractionPlan::FloatSession session(policy);
  Factor common{{0,1,2},{}};for(unsigned k=0;k<8;++k)common.entries.emplace(k,Number(Real(k+2)/8));AdaptiveFactor shared(common);
  std::vector<std::vector<AdaptiveFactor>> batches;
  for(unsigned i=0;i<lanes;++i){Factor f{{0,1,2},{}};for(unsigned k=0;k<8;++k)f.entries.emplace(k,Number(Complex{Real(k+3)/8,Real(i)/8}));batches.push_back({shared,AdaptiveFactor(f)});}
  ContractionPlan::FloatBatchStats cold;auto result=ContractionPlan::floating_batch(batches,1<<20,&session,&cold);check(bool(result));check(cold.input_reads==(enabled?8+8*lanes:16*lanes));
  for(unsigned i=0;i<lanes;++i)check((*result)[i]==oracle(batches[i]));
  ContractionPlan::FloatBatchStats warm;auto again=ContractionPlan::floating_batch(batches,1<<20,&session,&warm);check(again==result);check(warm.input_reads==(enabled?0:16*lanes));check((warm.reused_nodes>0)==enabled);
  // Equal values with distinct immutable owners cannot be reused by identity.
  batches.back()[0]=AdaptiveFactor(common);ContractionPlan::FloatBatchStats changed;
  auto same=ContractionPlan::floating_batch(batches,1<<20,&session,&changed);check(same==result);check(changed.input_reads==(enabled?16:16*lanes));
  // A rejected numeric call must not publish partial memo updates.
  auto bad=batches;bad.back()[1]=AdaptiveFactor(Factor{{0,1,2},{{0,Number(Integer(1)<<100)}}});check(!ContractionPlan::floating_batch(bad,1<<20,&session));
  ContractionPlan::FloatBatchStats recovered;auto after=ContractionPlan::floating_batch(batches,1<<20,&session,&recovered);check(after==result && recovered.reused_nodes==0);
  check(recovered.input_reads==(enabled?16+8*lanes:16*lanes));

 }
 std::cout<<"batch input proxy: actual extraction counts, 4/8/16 lanes, identity-only sharing, warm memo, policy bypass and rejected-call recovery passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
