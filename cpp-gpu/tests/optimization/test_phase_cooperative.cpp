#include "../../src/contraction/individual/back/phase-cooperative/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("phase cooperative check failed at "+std::to_string(l.line()));}
Complex mul(Complex a,Complex b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex add(Complex a,Complex b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
void near(Complex a,Complex b){using std::abs;check(abs(a.real-b.real)+abs(a.imag-b.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 const Real c=Real(0.6f),s=Real(0.8f);const std::array<Complex,4> matrix{Complex{c,0},Complex{0,s},Complex{0,s},Complex{c,0}};
 std::vector<std::array<Complex,4>> matrices(8,matrix);
 auto on=optimization::Policy{}.with("0130",true),off=on.with("0130",false);
 check(optimization::phase_cooperative(on,false).execute({true,8,matrices}));check(!optimization::phase_cooperative(off,true).execute({true,8,matrices}));
 check(!optimization::phase_cooperative(on).execute({false,8,matrices}));check(!optimization::phase_cooperative(on).execute({true,7,matrices}));
 matrices[1][0].real+=0.01f;check(!optimization::phase_cooperative(on).execute({true,8,matrices}));
ComputeExecutor::select(ComputeBackend::webgpu);setenv("CARRIER_PHASE_DEFER_AXES","5",1);setenv("CARRIER_PHASE_GATHER","1",1);
 std::vector<std::array<Complex,2>> input(10,std::array<Complex,2>{Complex{1,0},Complex{0,0}});PhaseComputeLayer layer;layer.spectrum={{1,Complex{Real(0.125f),0}}};layer.output.assign(10,matrix);
 std::vector<std::uint32_t> keys{0,1,511,1023};using std::sin;using std::cos;
 auto expected=[&](unsigned key){Complex value{Real(cos(Real(0.125f))),Real(sin(Real(0.125f)))};for(unsigned q=0;q<10;++q)value=mul(value,matrix[((key>>q)&1)*2]);return value;};
 std::uint64_t baseline=0;
 for(bool fused:{false,true})for(unsigned axes:{7u,8u,9u})for(bool enabled:{false,true}){
  setenv("CARRIER_PHASE_DEFER_AXES",std::to_string(axes).c_str(),1);
  setenv("CARRIER_PHASE_COOPERATIVE_GATHER",enabled?"0":"1",1);
  setenv("CARRIER_PHASE_GATHER_FUSED",fused?"1":"0",1);
  auto before=ComputeExecutor::statistics().upload_bytes;
  auto policy=optimization::Policy{}.with("0130",enabled);auto partial=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),true,policy);check(bool(partial));auto uploaded=ComputeExecutor::statistics().upload_bytes-before;if(!enabled)baseline=uploaded;else check(uploaded==baseline+((fused && axes>=8)?(axes+1)*sizeof(Complex):0));for(unsigned i=0;i<keys.size();++i)near((*partial)[i],expected(keys[i]));
  auto again=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),true,policy);check(bool(again));
  for(unsigned i=0;i<keys.size();++i)near((*again)[i],expected(keys[i]));

 }
 unsetenv("CARRIER_PHASE_COOPERATIVE_GATHER");unsetenv("CARRIER_PHASE_GATHER_FUSED");
 unsetenv("CARRIER_PHASE_DEFER_AXES");unsetenv("CARRIER_PHASE_GATHER");
 std::cout<<"phase cooperative: applicability, policy precedence and GPU amplitude oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
