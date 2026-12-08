#include "../../src/contraction/deferred/back/phase-grid/strategy.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("phase grid check failed at "+std::to_string(l.line()));}
Complex mul(Complex a,Complex b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex add(Complex a,Complex b){return {Real(a.real+b.real),Real(a.imag+b.imag)};}
void near(Complex a,Complex b){using std::abs;check(abs(a.real-b.real)+abs(a.imag-b.imag)<=std::max(Real(4096)*std::numeric_limits<Real>::epsilon(),Number::decimal("1e-60").real()));}
int main(){try{
 const Real c=Real(0.6f),s=Real(0.8f);const std::array<Complex,4> matrix{Complex{c,0},Complex{0,s},Complex{0,s},Complex{c,0}};
 for(bool enabled:{false,true}){
  const auto& strategy=optimization::phase_grid(optimization::Policy{}.with("0132",enabled));
  for(std::size_t limit:{1u,3u,7u,65535u})for(std::size_t groups:{0u,1u,7u,16u,65534u,65535u,65536u,131072u}){
   const auto x=strategy.execute({groups,limit});check(x<=limit);if(groups==0){check(x==0);continue;}check(x>0);
   const auto y=(groups+x-1)/x;check(x*y>=groups && x*y-groups<x);
   std::size_t next=0;for(std::size_t row=0;row<y;++row)for(std::size_t col=0;col<x;++col){const auto group=row*x+col;if(group>=groups)continue;check(group==next++);}check(next==groups);
   if(groups<=limit)check(x==groups);else if(enabled)check(std::has_single_bit(x));else check(x==limit);
   if(enabled && std::has_single_bit(groups))check(x*y==groups);
  }
  check(strategy.execute({65536,65535})==(enabled?32768u:65535u));
 }
ComputeExecutor::select(ComputeBackend::webgpu);setenv("CARRIER_PHASE_DEFER_AXES","5",1);setenv("CARRIER_PHASE_GATHER","1",1);
 std::vector<std::array<Complex,2>> input(10,std::array<Complex,2>{Complex{1,0},Complex{0,0}});PhaseComputeLayer layer;layer.spectrum={{1,Complex{Real(0.125f),0}}};layer.output.assign(10,matrix);
 std::vector<std::uint32_t> keys{0,1,511,1023};using std::sin;using std::cos;
 auto expected=[&](unsigned key){Complex value{Real(cos(Real(0.125f))),Real(sin(Real(0.125f)))};for(unsigned q=0;q<10;++q)value=mul(value,matrix[((key>>q)&1)*2]);return value;};
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0132",enabled);auto partial=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),false,policy);check(bool(partial));for(unsigned i=0;i<keys.size();++i)near((*partial)[i],expected(keys[i]));
  auto full=ComputeExecutor::phase_layers(input,std::span(&layer,1),{},false,policy);check(bool(full));for(unsigned i=0;i<1024;++i)near((*full)[i],expected(i));
  auto before=ComputeExecutor::statistics().dispatches;auto again=ComputeExecutor::phase_layers(input,std::span(&layer,1),{},false,policy);check(bool(again));check(ComputeExecutor::statistics().dispatches==before);
 }
 unsetenv("CARRIER_PHASE_DEFER_AXES");unsetenv("CARRIER_PHASE_GATHER");
 std::cout<<"phase grid: boundary coverage/padding and actual GPU ON/OFF generation/gather/promotion passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
