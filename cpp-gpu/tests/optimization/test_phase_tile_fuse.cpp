#include "../../src/contraction/deferred/back/phase-tile-fuse/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase tile fuse check failed");}
Complex mul(Complex a,Complex b){return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
Complex add(Complex a,Complex b){return {a.real+b.real,a.imag+b.imag};}
int main(){try{
 ComputeExecutor::select(ComputeBackend::webgpu);
 std::vector<std::array<Complex,2>> input(4,std::array<Complex,2>{Complex{0.6f,0},Complex{0,0.8f}});
 const std::array<Complex,4> m{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.spectrum={{1,Complex{0.125f,0}},{3,Complex{0.2f,0}}};layer.output.assign(4,m);
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0111",enabled);
  const auto& fusion=optimization::phase_tile_fusion(policy);
  check(fusion.execute({true,7,3})==(enabled?3u:0u));check(fusion.execute({true,7,9})==(enabled?7u:0u));check(fusion.execute({true,7,0})==0);check(fusion.execute({false,7,9})==0);
  for(bool partial:{false,true})for(unsigned count:{1u,2u,3u}){
   std::vector<PhaseComputeLayer> layers(count,layer);
   auto before=ComputeExecutor::statistics().phase_spectrum_allocations;
   auto dispatches=ComputeExecutor::statistics().dispatches;
   setenv("CARRIER_PHASE_DEFER_AXES","2",1);
   std::vector<std::uint32_t> keys{0,1,7,15};
   auto query=partial?std::optional<std::span<const std::uint32_t>>(keys):std::nullopt;
   auto result=ComputeExecutor::phase_layers(input,layers,query,true,policy);check(bool(result));
   check(ComputeExecutor::statistics().phase_spectrum_allocations-before==0);
   check(ComputeExecutor::statistics().dispatches-dispatches==(enabled?count:2*count));
   std::vector<Complex> oracle(16,Complex{1,0});for(unsigned key=0;key<16;++key)for(unsigned q=0;q<4;++q)oracle[key]=mul(oracle[key],input[q][(key>>q)&1]);
   for(unsigned k=0;k<count;++k){
    for(unsigned key=0;key<16;++key){float phase=((key&1)?-0.125f:0.125f)+((((key>>0)^(key>>1))&1)?-0.2f:0.2f);oracle[key]=mul(oracle[key],{std::cos(phase),std::sin(phase)});}
    for(unsigned q=0;q<4;++q)for(unsigned key=0;key<16;++key)if(!(key&(1u<<q))){auto a=oracle[key],b=oracle[key|(1u<<q)];oracle[key]=add(mul(m[0],a),mul(m[1],b));oracle[key|(1u<<q)]=add(mul(m[2],a),mul(m[3],b));}
   }
   for(unsigned i=0;i<result->size();++i){auto key=partial?keys[i]:i;check(std::abs((*result)[i].real-oracle[key].real)+std::abs((*result)[i].imag-oracle[key].imag)<0.00001f);}

  }
 }
 unsetenv("CARRIER_PHASE_DEFER_AXES");
 std::cout<<"phase tile fuse: axis bounds, ON fused/OFF separate dispatches and GPU dense oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
