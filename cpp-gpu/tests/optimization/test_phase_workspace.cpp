#include "../../src/contraction/deferred/back/phase-workspace/proxy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase workspace check failed");}
Complex mul(Complex a,Complex b){return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
Complex add(Complex a,Complex b){return {a.real+b.real,a.imag+b.imag};}
int main(){try{
 ComputeExecutor::select(ComputeBackend::webgpu);
 std::vector<std::array<Complex,2>> input(4,std::array<Complex,2>{Complex{1,0},Complex{0,0}});
 const std::array<Complex,4> m{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.spectrum={{1,Complex{0.125f,0}}};layer.output.assign(4,m);
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0126",enabled);
  optimization::PhaseWorkspace<unsigned> proxy;unsigned allocations=0;
  auto allocate=[&](std::size_t){return ++allocations;};
  for(unsigned slot=0;slot<6;++slot){proxy.acquire(slot,32,policy,allocate);proxy.acquire(slot,16,policy,allocate);proxy.acquire(slot,64,policy,allocate);}
  check(allocations==(enabled?12u:18u));
  bool failed=false;try{proxy.acquire(0,128,policy,[](std::size_t)->unsigned{throw std::runtime_error("allocation failure");});}catch(const std::runtime_error&){failed=true;}check(failed);
  auto previous=allocations;proxy.acquire(0,32,policy,allocate);check(allocations==previous+(enabled?0u:1u));
  for(unsigned count:{1u,2u,3u}){
   std::vector<PhaseComputeLayer> layers(count,layer);
   auto result=ComputeExecutor::phase_layers(input,layers,{},true,policy);check(bool(result));
   auto before=ComputeExecutor::statistics().phase_workspace_allocations;
   result=ComputeExecutor::phase_layers(input,layers,{},true,policy);check(bool(result));
   check(ComputeExecutor::statistics().phase_workspace_allocations-before==(enabled?0u:6u));
   auto local=input;for(unsigned k=0;k<count;++k)for(unsigned q=0;q<4;++q){auto a=local[q][0],b=local[q][1];if(q==0){a=mul(a,{std::cos(0.125f),std::sin(0.125f)});b=mul(b,{std::cos(0.125f),-std::sin(0.125f)});}local[q]={add(mul(m[0],a),mul(m[1],b)),add(mul(m[2],a),mul(m[3],b))};}
   for(unsigned key=0;key<16;++key){Complex expected{1,0};for(unsigned q=0;q<4;++q)expected=mul(expected,local[q][(key>>q)&1]);check(std::abs((*result)[key].real-expected.real)+std::abs((*result)[key].imag-expected.imag)<0.00001f);}
  }
 }
 std::cout<<"phase workspace: six-slot allocation policy, growth, failure retention and GPU amplitude oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
