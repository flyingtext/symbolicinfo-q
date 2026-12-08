#include "../../src/contraction/individual/back/phase-gather-scratch/proxy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("phase gather scratch check failed at "+std::to_string(l.line()));}
Complex mul(Complex a,Complex b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex add(Complex a,Complex b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
void near(Complex a,Complex b){using std::abs;check(abs(a.real-b.real)+abs(a.imag-b.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 const Real c=Real(0.6f),s=Real(0.8f);const std::array<Complex,4> matrix{Complex{c,0},Complex{0,s},Complex{0,s},Complex{c,0}};
 for(bool enabled:{false,true}){
  optimization::PhaseGatherScratch<unsigned> proxy;unsigned allocations=0;std::vector<std::size_t> sizes;
  auto policy=optimization::Policy{}.with("0123",enabled);
  auto allocate=[&](std::size_t bytes){sizes.push_back(bytes);return ++allocations;};
  for(unsigned slot=0;slot<5;++slot){proxy.acquire(slot,33,100,policy,false,allocate);proxy.acquire(slot,32,100,policy,false,allocate);proxy.acquire(slot,80,100,policy,false,allocate);}
  check(allocations==(enabled?10u:15u));check(sizes.front()==64);check(sizes.back()==100);
  bool failed=false;try{proxy.acquire(0,100,100,policy.with("0123",false),false,[](std::size_t)->unsigned{throw std::runtime_error("allocation failure");});}catch(const std::runtime_error&){failed=true;}check(failed);check(proxy.resource(0)==0);
  auto previous=allocations;proxy.acquire(0,16,100,policy,false,allocate);check(allocations==previous+1);
 }
 check(optimization::gather_scratch_strategy({},false).execute({16,32}));
 check(!optimization::gather_scratch_strategy({},true).execute({16,32}));
ComputeExecutor::select(ComputeBackend::webgpu);setenv("CARRIER_PHASE_DEFER_AXES","5",1);setenv("CARRIER_PHASE_GATHER","1",1);
 std::vector<std::array<Complex,2>> input(10,std::array<Complex,2>{Complex{1,0},Complex{0,0}});PhaseComputeLayer layer;layer.spectrum={{1,Complex{Real(0.125f),0}}};layer.output.assign(10,matrix);
 std::vector<std::uint32_t> keys{0,1,511,1023};using std::sin;using std::cos;
 auto expected=[&](unsigned key){Complex value{Real(cos(Real(0.125f))),Real(sin(Real(0.125f)))};for(unsigned q=0;q<10;++q)value=mul(value,matrix[((key>>q)&1)*2]);return value;};
 for(bool fused:{false,true})for(bool enabled:{false,true}){
  setenv("CARRIER_PHASE_GATHER_REUSE",enabled?"0":"1",1);
  setenv("CARRIER_PHASE_GATHER_FUSED",fused?"1":"0",1);
  auto policy=optimization::Policy{}.with("0123",enabled);auto partial=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),false,policy);check(bool(partial));for(unsigned i=0;i<keys.size();++i)near((*partial)[i],expected(keys[i]));
  auto before=ComputeExecutor::statistics().phase_gather_allocations;
  auto again=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),false,policy);check(bool(again));
  check(ComputeExecutor::statistics().phase_gather_allocations-before==(enabled?0u:(fused?4u:5u)));
  for(unsigned i=0;i<keys.size();++i)near((*again)[i],expected(keys[i]));

 }
 unsetenv("CARRIER_PHASE_GATHER_REUSE");unsetenv("CARRIER_PHASE_GATHER_FUSED");
 unsetenv("CARRIER_PHASE_DEFER_AXES");unsetenv("CARRIER_PHASE_GATHER");
 std::cout<<"phase gather scratch: allocation counts, policy/environment precedence and GPU partial amplitude oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
