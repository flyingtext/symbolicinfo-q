#include "../../src/contraction/individual/back/phase-fence/command.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,const std::source_location at=std::source_location::current()){if(!b)throw std::runtime_error("phase fence check failed at line "+std::to_string(at.line()));}
Complex mul(Complex a,Complex b){return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
Complex add(Complex a,Complex b){return {a.real+b.real,a.imag+b.imag};}
int main(){try{
 ComputeExecutor::select(ComputeBackend::webgpu);
 std::vector<std::array<Complex,2>> input(4,std::array<Complex,2>{Complex{1,0},Complex{0,0}});
 const std::array<Complex,4> m{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.spectrum={{1,Complex{0.125f,0}}};layer.output.assign(4,m);
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0117",enabled);unsigned waits=0;std::function<void()> wait=[&]{++waits;};
  optimization::phase_fence(policy).execute({false,wait});check(waits==1);optimization::phase_fence(policy).execute({true,wait});check(waits==(enabled?1u:2u));
  for(unsigned count:{1u,2u,3u,9u,17u}){
   std::vector<PhaseComputeLayer> layers(count,layer);auto before=ComputeExecutor::statistics().phase_submission_waits;
   auto result=ComputeExecutor::phase_layers(input,layers,{},true,policy);check(bool(result));check(ComputeExecutor::statistics().phase_submission_waits-before==(enabled?(count-1)/8:count));
   setenv("CARRIER_GPU_SEPARATE_PASSES","1",1);auto reference=ComputeExecutor::phase_layers(input,layers,{},true,policy.with("0117",false));unsetenv("CARRIER_GPU_SEPARATE_PASSES");check(bool(reference));check(*result==*reference);
   auto local=input;for(unsigned k=0;k<count;++k)for(unsigned q=0;q<4;++q){auto a=local[q][0],b=local[q][1];if(q==0){a=mul(a,{std::cos(0.125f),std::sin(0.125f)});b=mul(b,{std::cos(0.125f),-std::sin(0.125f)});}local[q]={add(mul(m[0],a),mul(m[1],b)),add(mul(m[2],a),mul(m[3],b))};}
   for(unsigned key=0;key<16;++key){Complex expected{1,0};for(unsigned q=0;q<4;++q)expected=mul(expected,local[q][(key>>q)&1]);check(std::abs((*result)[key].real-expected.real)+std::abs((*result)[key].imag-expected.imag)<0.00001f);}
  }
 }
 {optimization::PhaseSubmissionWindow window(true,8,128);unsigned waits=0;auto wait=[&]{++waits;};window.before(80,wait);window.submitted(80,false,wait);check(waits==0);window.before(80,wait);check(waits==1);window.submitted(80,false,wait);window.before(256,wait);check(waits==2);window.submitted(256,true,wait);check(waits==2);}
 std::cout<<"phase fence: ON/OFF explicit wait counts, bounded in-flight layer waits and GPU readback oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
