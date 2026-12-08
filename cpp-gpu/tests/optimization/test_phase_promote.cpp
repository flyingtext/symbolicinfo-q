#include "../../src/contraction/deferred/back/phase-promote/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("RX arithmetic check failed at "+std::to_string(l.line()));}
Complex mul(Complex a,Complex b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex add(Complex a,Complex b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
void near(Complex a,Complex b){using std::abs;check(abs(a.real-b.real)+abs(a.imag-b.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 const Real c=Real(0.6f),s=Real(0.8f);const std::array<Complex,4> matrix{Complex{c,0},Complex{0,s},Complex{0,s},Complex{c,0}};
 for(bool enabled:{false,true}){
  const auto& strategy=optimization::phase_promotion(optimization::Policy{}.with("0114",enabled));
  check(strategy.execute({5,0})==enabled);check(strategy.execute({5,3})==enabled);check(strategy.execute({0,0}));check(strategy.execute({2,5}));
 }
ComputeExecutor::select(ComputeBackend::webgpu);setenv("CARRIER_PHASE_DEFER_AXES","5",1);setenv("CARRIER_PHASE_GATHER","1",1);
 std::vector<std::array<Complex,2>> input(10,std::array<Complex,2>{Complex{1,0},Complex{0,0}});PhaseComputeLayer layer;layer.spectrum={{1,Complex{Real(0.125f),0}}};layer.output.assign(10,matrix);
 std::vector<std::uint32_t> keys{0,1,511,1023};using std::sin;using std::cos;
 auto expected=[&](unsigned key){Complex value{Real(cos(Real(0.125f))),Real(sin(Real(0.125f)))};for(unsigned q=0;q<10;++q)value=mul(value,matrix[((key>>q)&1)*2]);return value;};
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0114",enabled);auto partial=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),false,policy);check(bool(partial));for(unsigned i=0;i<keys.size();++i)near((*partial)[i],expected(keys[i]));
  auto prior=ComputeExecutor::statistics().dispatches;
  auto full=ComputeExecutor::phase_layers(input,std::span(&layer,1),{},false,policy);check(bool(full));check(enabled?ComputeExecutor::statistics().dispatches-prior==5:ComputeExecutor::statistics().dispatches-prior!=5);for(unsigned i=0;i<1024;++i)near((*full)[i],expected(i));
  auto before=ComputeExecutor::statistics().dispatches;auto again=ComputeExecutor::phase_layers(input,std::span(&layer,1),{},false,policy);check(bool(again));check(ComputeExecutor::statistics().dispatches==before);
 }
 unsetenv("CARRIER_PHASE_DEFER_AXES");unsetenv("CARRIER_PHASE_GATHER");
 std::cout<<"phase promotion: ON remaining-axis dispatch/OFF rebuild, full amplitude oracle and complete-cache reuse passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
