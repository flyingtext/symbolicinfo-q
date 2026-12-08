#include "carrier/contraction/deferred/back/webgpu_graph_program.hpp"
#include "../../src/contraction/deferred/back/last-use/strategy.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;using namespace carrier::optimization;
void check(bool v,std::source_location w=std::source_location::current()){if(!v)throw std::runtime_error("arena check at line "+std::to_string(w.line()));}
int main(int argc,char**){try {
 const auto on=Policy{}.with("0157",true),off=on.with("0157",false);
 for(bool split:{false,true})for(const auto& policy:{on,off}) {
  auto arena=arena_allocator(policy,split,4,40);check(arena->semantic()==Semantic::deferred && arena->engine()==Engine::contraction);
  check(arena->reserve(8)==4);check(arena->reserve(4)==12);
  arena->release(4,8);check(arena->reserve(3)==(policy.enabled("0157")?4:16));
  if(policy.enabled("0157") && split)check(arena->reserve(5)==7);else check(arena->reserve(5)==(policy.enabled("0157")?16:19));
  check(!arena->reserve(41));
  bool caught=false;try{arena->release(100,2);}catch(const std::invalid_argument&){caught=true;}check(caught);
 }
 auto overflow=arena_allocator(off,true,std::numeric_limits<std::size_t>::max()-1);check(!overflow->reserve(2));check(overflow->reserve(1).has_value());
 const DenseKernel::Scopes scopes{{0,1},{0,2},{2,3}};std::vector<AdaptiveFactor> factors;
 for(unsigned i=0;i<scopes.size();++i){Factor f{scopes[i],{}};for(unsigned key=0;key<4;++key)f.entries.emplace(key,Number(Real(key+i+1)));factors.emplace_back(f);}
 const std::vector<DenseProgram::Step> steps{{0,{0,1},0},{1,{3},1},{2,{4,2},2},{3,{5},3}};
 Number expected;for(unsigned key=0;key<16;++key){Number product=1;for(const auto& f:factors){unsigned local=0;for(unsigned j=0;j<f.variables().size();++j)if((key>>f.variables()[j].convert_to<unsigned>())&1)local|=1u<<j;product=product*f.at(local);}expected=expected+product;}
 for(bool reuse:{false,true})for(bool fuse:{false,true}) {
  const auto policy=Policy{}.with("0157",reuse).with("0158",fuse);
  const auto p=DenseProgram::compile(scopes,steps,{6},65536,policy);check(bool(p));check(p->arena_cells()==(fuse?3:(reuse?6:9)));
  const auto result=p->execute(factors,RepresentationPolicy{.optimizations=policy});check(bool(result) && result->front().at(0)==expected);
 }
 Factor raw{{0,1,2,3},{}};for(unsigned i=0;i<16;++i)raw.entries.emplace(i,Number(Real(i+1)));
 const std::vector<AdaptiveFactor> source{AdaptiveFactor(raw)};
 std::size_t batch_bytes[2]{},scalar_bytes[2]{};
 for(unsigned reuse=0;reuse<2;++reuse) {
  const auto policy=Policy{}.with("0157",bool(reuse)).with("0158",false);
  ContractionPlan::FloatSession session(policy);ContractionPlan::FloatBatchStats batch;
  const auto result=ContractionPlan::floating_batch(std::vector<std::vector<AdaptiveFactor>>(4,source),1<<20,&session,&batch);check(bool(result));for(const auto& x:*result)check(x==Number(136));batch_bytes[reuse]=batch.workspace_bytes;
  ContractionPlan::FloatStats scalar;const auto sum=ContractionPlan::floating_sum(source,16,1<<20,&scalar,&session,nullptr,false);check(bool(sum) && *sum==Number(136));scalar_bytes[reuse]=scalar.workspace_bytes;
 }
 check(batch_bytes[1]<batch_bytes[0]);check(scalar_bytes[1]<scalar_bytes[0]);
#ifdef CARRIER_ARENA_GPU
 if(argc>1) {
  ComputeExecutor::select(ComputeBackend::webgpu);
  for(const auto& policy:{on,off}) {
   const auto graph=WebGpuGraphProgram::compile(scopes,steps,{6},policy);check(bool(graph));check(graph->arena_cells()==(policy.enabled("0157")?18:21));
   const auto result=graph->execute(factors,RepresentationPolicy{.optimizations=policy});check(bool(result) && result->front().at(0)==expected);
  }
 }
#endif
 std::cout<<"arena: best-fit/reference layouts, overflow/budget, fusion combinations, scalar/batch memory and exact results passed\n";
#ifdef CARRIER_ARENA_GPU
}catch(const GpuUnavailable& e){std::cerr<<e.what();return 77;
#endif
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
