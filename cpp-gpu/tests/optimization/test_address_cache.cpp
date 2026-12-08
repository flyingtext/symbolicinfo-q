#include "carrier/contraction/deferred/back/webgpu_graph_program.hpp"
#include "../../src/contraction/deferred/back/dense-address-cache/proxy.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <future>
#include <atomic>
#include <iostream>
#include <source_location>
using namespace carrier;
using namespace carrier::optimization;
void check(bool v,std::source_location w=std::source_location::current()){if(!v)throw std::runtime_error("address cache check at line "+std::to_string(w.line()));}
int main(int argc,char**){try {
 const Integer a=Integer(1)<<100,b=a+1,c=a+2;
 const DenseKernel::Scopes scopes{{a,b},{b,c}};
 const auto on=Policy{}.with("0155",true),off=on.with("0155",false);
 auto first=DenseKernel::compile(scopes,b,10,on);check(bool(first));
 check(first==DenseKernel::compile(scopes,b,10,on));
 auto direct=DenseKernel::compile(scopes,b,10,off);check(direct!=first && direct!=DenseKernel::compile(scopes,b,10,off));
 check(first!=DenseKernel::compile(scopes,b,10,on.with("0163",false)));
 check(!DenseKernel::compile(scopes,b,2,on));check(!DenseKernel::compile({{b,a}},b,10,on));check(!DenseKernel::compile(scopes,c+1,10,on));
 const std::vector<Number> x{1,2,3,4},y{5,6,7,8};const std::vector<std::span<const Number>> inputs{x,y};
 for(const auto& kernel:{first,direct}) {check(kernel->output_scope()==std::vector<Integer>({a,c}));for(unsigned k=0;k<4;++k){Number expected;for(unsigned bit=0;bit<2;++bit)expected=expected+x[(k&1)|(bit<<1)]*y[bit|((k>>1)<<1)];check(kernel->cell(inputs,k)==expected);}}
 CachedAddressPlan cached;unsigned calls=0;
 auto compute=[&]{++calls;return first;};
 cached.execute({scopes,b,10,on,compute});cached.execute({scopes,b,10,on,compute});check(calls==1);
 for(unsigned i=0;i<65;++i)cached.execute({{{a+i+10}},a,10,on,compute});
 auto before=calls;cached.execute({scopes,b,10,on,compute});check(calls==before+1);
 DenseKernel::Scopes large(16);for(auto& s:large)for(unsigned i=0;i<12;++i)s.push_back(a+i);
 auto big=DenseKernel::compile(large,a,12,off);check(bool(big));
 CachedAddressPlan budget;auto produce_big=[&]{++calls;return big;};
 for(unsigned i=0;i<17;++i)budget.execute({{{a+i}},a,12,on,produce_big});
 before=calls;budget.execute({{{a}},a,12,on,produce_big});check(calls==before+1);
 CachedAddressPlan recovering;unsigned attempts=0;
 auto fail=[&]() -> std::shared_ptr<const DenseKernel>{if(++attempts==1)throw std::runtime_error("producer");return first;};
 bool caught=false;try{recovering.execute({scopes,b,10,on,fail});}catch(const std::runtime_error&){caught=true;}check(caught);
 recovering.execute({scopes,b,10,on,fail});recovering.execute({scopes,b,10,on,fail});check(attempts==2);
 CachedAddressPlan concurrent;std::atomic<unsigned> count=0;std::vector<std::future<std::shared_ptr<const DenseKernel>>> workers;
 for(unsigned i=0;i<8;++i)workers.push_back(std::async(std::launch::async,[&]{return concurrent.execute({scopes,b,10,on,[&]{++count;return first;}});}));
 for(auto& worker:workers)check(worker.get()==first);check(count>=1 && count<=8);
 const std::vector<AdaptiveFactor> factors{AdaptiveFactor(Factor{{a,b},{{0,1},{1,2},{2,3},{3,4}}}),AdaptiveFactor(Factor{{b,c},{{0,5},{1,6},{2,7},{3,8}}})};
 const auto plan=ContractionPlan::compile(scopes,{c});
 for(const auto& policy:{on,off,on,off}) {
  RepresentationPolicy representation{.optimizations=policy};
  const auto program=DenseProgram::compile(scopes,{{b,{0,1},0},{a,{2},1}},{3},65536,policy);check(bool(program));
  const auto result=program->execute(factors,representation);check(bool(result) && result->size()==1);check(result->front().at(0)==Number(57) && result->front().at(1)==Number(77));
  const auto contracted=plan.execute(factors,representation,false);check(contracted.size()==1 && contracted.front().at(0)==Number(57) && contracted.front().at(1)==Number(77));
 }

 Factor constant;for(unsigned i=0;i<5;++i)constant.variables.push_back(a+i);
 for(unsigned i=0;i<32;++i)constant.entries.emplace(i,Number(Real(1)));
 const std::vector<AdaptiveFactor> constant_input{AdaptiveFactor(constant)};
 const DenseKernel::Scopes constant_scopes{constant.variables};
 const std::vector<DenseProgram::Step> constant_steps{{a,{0},0},{b,{1},1}};
 const auto constant_program=DenseProgram::compile(constant_scopes,constant_steps,{2},65536,on);check(bool(constant_program));
 for(bool choose:{true,false,true,false}) {
  RepresentationPolicy policy;policy.optimizations=on.with("0140",choose);
  const auto result=constant_program->execute(constant_input,policy);check(bool(result));
  check(result->front().units()==(choose?1:8));
  for(unsigned key=0;key<8;++key)check(result->front().at(key)==Number(4));
 }
#ifdef CARRIER_ADDRESS_GPU
 if(argc>1) {
  ComputeExecutor::select(ComputeBackend::webgpu);
  for(const auto& policy:{on,off,on.with("0041",false),off.with("0041",false)}) {
   const auto graph=WebGpuGraphProgram::compile(constant_scopes,constant_steps,{2},policy);check(bool(graph));
   for(bool choose:{true,false,true,false}) {
    RepresentationPolicy representation;representation.optimizations=policy.with("0140",choose);
    const auto result=graph->execute(constant_input,representation);check(bool(result));
    check(result->front().units()==(choose?1:8));
    for(unsigned key=0;key<8;++key)check(result->front().at(key)==Number(4));
   }
  }
 }
#endif
 std::cout<<"address cache: reuse/reference, complete policy, prelookup validation, FIFO/budget, exceptions, concurrency and dense execution passed\n";
}catch(const GpuUnavailable& e){std::cerr<<e.what();return 77;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
