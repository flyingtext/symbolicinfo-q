#include "../../src/contraction/deferred/back/root-only/strategy.hpp"
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location w=std::source_location::current()){if(!v)throw std::runtime_error("root-only check at line "+std::to_string(w.line()));}
Number oracle(const std::vector<AdaptiveFactor>& factors){Number sum;for(unsigned key=0;key<16;++key){Number product=1;for(const auto& f:factors){Integer local=0;for(unsigned i=0;i<f.variables().size();++i)if((key>>f.variables()[i].convert_to<unsigned>())&1)local|=Integer(1)<<i;product=product*f.at(local);}sum=sum+product;}return sum;}
int main(){try {
 const DenseKernel::Scopes scopes{{0,1},{0,2},{2,3}};
 const std::vector<DenseProgram::Step> steps{{0,{0,1},0},{1,{3},1},{2,{4,2},2},{3,{5},3}};
 for(bool workspace_reuse:{true,false,true}) for(bool notifications:{false,true}) for(bool collect:{false,true})for(bool roots_only:{false,true})for(bool fuse:{false,true})for(bool reuse:{false,true}) {
  const auto policy=Policy{}.with("0010",workspace_reuse).with("0053",notifications).with("0161",collect).with("0159",roots_only).with("0158",fuse).with("0157",reuse);
  check((dynamic_cast<const RootOnlyExecution*>(&dense_execution(policy))!=nullptr)==roots_only);
  const auto program=DenseProgram::compile(scopes,steps,{6},65536,policy);check(bool(program));
  for(bool integer:{false,true}) {
   std::vector<AdaptiveFactor> factors;
   for(unsigned i=0;i<3;++i){Factor f{scopes[i],{}};for(unsigned key=0;key<4;++key)f.entries.emplace(key,integer?Number(Integer((Integer(1)<<130)+key+i)):Number(Complex{Real(key+i+1)/Real(4),Real(i)/Real(8)}));factors.emplace_back(f);}
   const RepresentationPolicy representation=integer?RepresentationPolicy{false,false,0,4,policy}:RepresentationPolicy{.optimizations=policy};
   const auto expected=oracle(factors);DenseProgram::ExecutionStats stats;
   const auto result=program->execute(factors,representation,&stats);check(bool(result) && result->size()==1 && result->front().at(0)==expected);
   check(stats.used_arena==roots_only && !stats.cache_hit && stats.restored_factors==(roots_only?1:4-program->fused_steps()));
   DenseProgram::ExecutionStats warm;const auto again=program->execute(factors,representation,&warm);check(again->front().at(0)==expected && warm.cache_hit==workspace_reuse);check(warm.restored_factors==(workspace_reuse?0:stats.restored_factors));
   auto switched=representation;switched.optimizations=policy.with("0159",!roots_only);
   DenseProgram::ExecutionStats changed;const auto other=program->execute(factors,switched,&changed);check(other->front().at(0)==expected && changed.used_arena!=roots_only && !changed.cache_hit);
   auto updated=factors;
   for(bool next_reuse:{true,false,true}) {
    Factor replacement{scopes[0],{}};
    for(unsigned key=0;key<4;++key)replacement.entries.emplace(key,updated[0].at(key)*Number(2));
    updated[0]=AdaptiveFactor(replacement);
    auto next_policy=representation;next_policy.optimizations=next_policy.optimizations.with("0010",next_reuse);
    const auto next_expected=oracle(updated);
    DenseProgram::ExecutionStats fresh_stats;
    const auto fresh=program->execute(updated,next_policy,&fresh_stats);
    check(fresh && fresh->front().at(0)==next_expected && !fresh_stats.cache_hit);
    DenseProgram::ExecutionStats repeated_stats;
    const auto repeated=program->execute(updated,next_policy,&repeated_stats);
    check(repeated && repeated->front().at(0)==next_expected && repeated_stats.cache_hit==next_reuse);
   }
   std::vector<AdaptiveFactor> overflowing;
   for(const auto& shape:scopes) {
    Factor huge{shape,{}};for(unsigned key=0;key<4;++key)huge.entries.emplace(key,Number(Real(1e30f)));
    overflowing.emplace_back(huge);
   }
   bool rejected=false;
   try {(void)program->execute(overflowing,representation);}
   catch(const std::domain_error&) {rejected=true;}
   catch(const std::overflow_error&) {rejected=true;}
   check(rejected);
   auto recovered=program->execute(factors,representation);
   check(recovered && recovered->front().at(0)==expected);
   auto worker=std::async(std::launch::async,[&]{return program->execute(factors,representation)->front().at(0);});check(worker.get()==expected);
  }
 }
 // Requested intermediate roots must survive later consumers in both paths.
 const std::vector<AdaptiveFactor> input{AdaptiveFactor(Factor{{0,1},{{0,1},{1,2},{2,3},{3,4}}}),AdaptiveFactor(Factor{{0,2},{{0,2},{1,3},{2,4},{3,5}}}),AdaptiveFactor(Factor{{2,3},{{0,3},{1,4},{2,5},{3,6}}})};
 for(bool enabled:{false,true}) {
  const auto policy=Policy{}.with("0159",enabled);const auto p=DenseProgram::compile(scopes,steps,{3,6},65536,policy);check(bool(p));
  DenseProgram::ExecutionStats stats;const auto out=p->execute(input,RepresentationPolicy{false,false,0,4,policy},&stats);check(bool(out) && out->size()==2);
  for(unsigned key=0;key<4;++key){Number expected;for(unsigned bit=0;bit<2;++bit)expected=expected+input[0].at(bit|((key&1)<<1))*input[1].at(bit|(key&2));check((*out)[0].at(key)==expected);}
  check((*out)[1].at(0)==oracle(input));check(stats.restored_factors==(enabled?2:4-p->fused_steps()));
 }
 std::cout<<"root-only: actual restoration counts, materialized consumers, exact integer/complex oracle, eight policies, warm cache, concurrency and retained roots passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
