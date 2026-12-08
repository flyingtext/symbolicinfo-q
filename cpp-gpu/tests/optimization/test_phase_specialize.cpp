#include "../../src/contraction/deferred/back/phase-specialize/strategy.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <iostream>
#include <cmath>
#include <cstdlib>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase specialization check failed");}
Complex mul(Complex a,Complex b){return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real};}
int main(){try{
 auto on=optimization::Policy{}.with("0131",true),off=optimization::Policy{}.with("0131",false);const optimization::Policy defaults;
 auto selected=[&](const optimization::Policy& p,bool streaming,unsigned width,unsigned chunks,unsigned steps,bool inherited){return optimization::phase_specialization(p).execute({streaming,width,chunks,steps,inherited,p});};
 check(selected(on,true,20,4,64,false));check(!selected(off,true,20,4,64,true));check(!selected(defaults,true,20,4,64,false));
 check(!selected(on,false,20,4,64,true));check(!selected(on,true,19,4,64,true));check(!selected(on,true,20,5,64,true));check(!selected(on,true,20,4,65,true));
 ComputeExecutor::select(ComputeBackend::webgpu);setenv("CARRIER_PHASE_SPECIALIZE","0",1);
 std::vector<std::array<Complex,2>> input(20,std::array<Complex,2>{Complex{1,0},Complex{0,0}});
 const std::array<Complex,4> matrix{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.output.assign(20,matrix);std::vector<std::uint32_t> keys{0,1,(1u<<20)-1};
 for(unsigned turn=0;turn<3;++turn){const auto& policy=turn==0?off:on;const Real angle=turn==2?0.25f:0.125f;layer.spectrum={{1,Complex{angle,0}}};
  auto before=ComputeExecutor::statistics().phase_specializations;auto result=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),true,policy);check(bool(result));auto after=ComputeExecutor::statistics().phase_specializations;
  check(turn==1?after>before:after==before);
  for(unsigned i=0;i<keys.size();++i){Complex expected{std::cos(angle),std::sin(angle)};for(unsigned q=0;q<20;++q)expected=mul(expected,matrix[((keys[i]>>q)&1)*2]);check(std::abs((*result)[i].real-expected.real)+std::abs((*result)[i].imag-expected.imag)<0.00001f);}
 }
 unsetenv("CARRIER_PHASE_SPECIALIZE");std::cout<<"phase specialization: eligibility, explicit policy precedence, actual GPU generation/OFF bypass and coefficient-independent reuse passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
