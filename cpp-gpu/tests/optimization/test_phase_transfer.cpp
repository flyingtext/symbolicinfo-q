#include "../../src/contraction/deferred/back/phase-transfer/command.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
#include <bit>
#include <iostream>
using namespace carrier;
void check(bool b){if(!b)throw std::runtime_error("phase transfer check failed");}
int main(){try{
 ComputeExecutor::select(ComputeBackend::webgpu);
 std::vector<std::array<Complex,2>> input(16,std::array<Complex,2>{Complex{1,0},Complex{0,0}});
 const std::array<Complex,4> m{Complex{0.6f,0},Complex{0,0.8f},Complex{0,0.8f},Complex{0.6f,0}};
 PhaseComputeLayer layer;layer.output.assign(16,m);
 for(unsigned i=0;i<1025;++i)layer.spectrum.push_back({(i*32)|7,Complex{0.000125f,0}});
 std::vector<std::uint32_t> keys{0,1,32767,65535};
 for(bool enabled:{false,true}){
  auto policy=optimization::Policy{}.with("0116",enabled);
  const auto& command=optimization::phase_transfer(policy);
  check(!command.execute({8*1024*1024-1,1023}));check(command.execute({8*1024*1024,1})==enabled);check(command.execute({8,1024})==enabled);
  auto before=ComputeExecutor::statistics().phase_transfer_waits;
  auto result=ComputeExecutor::phase_layers(input,std::span(&layer,1),std::span<const std::uint32_t>(keys),true,policy);check(bool(result));
  check(ComputeExecutor::statistics().phase_transfer_waits-before==(enabled?1u:0u));
  for(unsigned i=0;i<keys.size();++i){const auto ones=std::popcount(keys[i]);float magnitude=std::pow(0.6f,16-ones)*std::pow(0.8f,ones);float angle=1025*0.000125f+ones*std::acos(-1.0f)/2;check(std::abs((*result)[i].real-magnitude*std::cos(angle))+std::abs((*result)[i].imag-magnitude*std::sin(angle))<0.00001f);}
 }
 std::cout<<"phase transfer: byte/write boundaries, actual GPU staging waits and amplitude oracle passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
