#include "../../src/contraction/deferred/back/phase-table/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase table check failed");}
Complex mul(Complex a,Complex b){return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
Complex add(Complex a,Complex b){return {a.real+b.real,a.imag+b.imag};}
int main(){try{
 ComputeExecutor::select(ComputeBackend::webgpu);
 std::vector<std::array<Complex,2>> input(11,std::array<Complex,2>{Complex{0.6f,0},Complex{0,0.8f}});
 const std::array<Complex,4> m{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.spectrum={{1,Complex{0.125f,0}},{1026,Complex{0.2f,0}},{384,Complex{0.03125f,0}},{1536,Complex{-0.0625f,0}},{1152,Complex{0.125f,0}},{256,Complex{0.0375f,0}},{0,Complex{-0.0625f,0}}};layer.output.assign(11,m);
 for(unsigned count:{1u,2u,3u}){std::uint64_t baseline=0;
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0110",enabled);
  setenv("CARRIER_PHASE_TABLES",enabled?"0":"1",1);
  check(optimization::phase_tables(policy,!enabled).execute({11,7})==enabled);check(!optimization::phase_tables(policy,!enabled).execute({10,7}));
   std::vector<PhaseComputeLayer> layers(count,layer);
   auto before=ComputeExecutor::statistics().upload_bytes;
   auto dispatches=ComputeExecutor::statistics().dispatches;
   auto result=ComputeExecutor::phase_layers(input,layers,{},true,policy);check(bool(result));
   auto uploaded=ComputeExecutor::statistics().upload_bytes-before;if(!enabled)baseline=uploaded;else check(uploaded==baseline+count*72*sizeof(Complex));
   std::vector<Complex> oracle(2048,Complex{1,0});for(unsigned key=0;key<2048;++key)for(unsigned q=0;q<11;++q)oracle[key]=mul(oracle[key],input[q][(key>>q)&1]);
   for(unsigned k=0;k<count;++k){
    for(unsigned key=0;key<2048;++key){float phase=((key&1)?-0.125f:0.125f)+((((key>>1)^(key>>10))&1)?-0.2f:0.2f);phase+=((((key>>7)^(key>>8))&1)?-0.03125f:0.03125f)+((((key>>9)^(key>>10))&1)?0.0625f:-0.0625f)+((((key>>7)^(key>>10))&1)?-0.125f:0.125f)+(((key>>8)&1)?-0.0375f:0.0375f)-0.0625f;oracle[key]=mul(oracle[key],{std::cos(phase),std::sin(phase)});}
    for(unsigned q=0;q<11;++q)for(unsigned key=0;key<2048;++key)if(!(key&(1u<<q))){auto a=oracle[key],b=oracle[key|(1u<<q)];oracle[key]=add(mul(m[0],a),mul(m[1],b));oracle[key|(1u<<q)]=add(mul(m[2],a),mul(m[3],b));}
   }
   for(unsigned key=0;key<2048;++key)check(std::abs((*result)[key].real-oracle[key].real)+std::abs((*result)[key].imag-oracle[key].imag)<0.00001f);

  }
 }
 unsetenv("CARRIER_PHASE_TABLES");
 std::cout<<"phase table: width boundary, table upload size and GPU dense oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
