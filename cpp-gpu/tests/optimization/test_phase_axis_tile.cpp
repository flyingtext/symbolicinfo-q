#include "../../src/contraction/deferred/back/phase-axis-tile/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase axis tile check failed");}
Complex mul(Complex a,Complex b){return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
Complex add(Complex a,Complex b){return {a.real+b.real,a.imag+b.imag};}
int main(){try{
 ComputeExecutor::select(ComputeBackend::webgpu);
 std::vector<std::array<Complex,2>> input(11,std::array<Complex,2>{Complex{0.6f,0},Complex{0,0.8f}});
 const std::array<Complex,4> m{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.spectrum={{1,Complex{0.125f,0}},{7,Complex{0.2f,0}}};layer.output.assign(11,m);
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0142",enabled);
  const auto& strategy=optimization::phase_axis_tiles(policy);
  for(bool mixing:{false,true}){auto steps=strategy.execute({12,10,4,7,0,mixing});check(steps.size()==(enabled?12u:44u));unsigned cross=0;for(const auto& step:steps)if(step.chunk!=step.peer){++cross;check(step.mode==(mixing?7u:6u));}check(cross==4);}

  for(unsigned count:{1u,2u,3u}){
   std::vector<PhaseComputeLayer> layers(count,layer);
   auto before=ComputeExecutor::statistics().dispatches;
   auto result=ComputeExecutor::phase_layers(input,layers,{},true,policy);check(bool(result));
   // Only the first identical layer needs its 3 tiled (or 11 scalar) Walsh steps.
   check(ComputeExecutor::statistics().dispatches-before==count*(enabled?7u:23u)-(count-1)*(enabled?3u:11u));
   std::vector<Complex> oracle(2048,Complex{1,0});for(unsigned key=0;key<2048;++key)for(unsigned q=0;q<11;++q)oracle[key]=mul(oracle[key],input[q][(key>>q)&1]);
   for(unsigned k=0;k<count;++k){
    for(unsigned key=0;key<2048;++key){float phase=((key&1)?-0.125f:0.125f)+((((key>>0)^(key>>1)^(key>>2))&1)?-0.2f:0.2f);oracle[key]=mul(oracle[key],{std::cos(phase),std::sin(phase)});}
    for(unsigned q=0;q<11;++q)for(unsigned key=0;key<2048;++key)if(!(key&(1u<<q))){auto a=oracle[key],b=oracle[key|(1u<<q)];oracle[key]=add(mul(m[0],a),mul(m[1],b));oracle[key|(1u<<q)]=add(mul(m[2],a),mul(m[3],b));}
   }
   for(unsigned key=0;key<2048;++key)check(std::abs((*result)[key].real-oracle[key].real)+std::abs((*result)[key].imag-oracle[key].imag)<0.00001f);

  }
 }
 std::cout<<"phase axis tile: cross-chunk schedule, ON tiled/OFF axis dispatches and GPU dense oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
