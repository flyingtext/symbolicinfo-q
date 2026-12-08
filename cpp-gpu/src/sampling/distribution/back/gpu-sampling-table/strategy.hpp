#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
namespace carrier::optimization {
class GpuSamplingTable final : public StageAction<Semantic::distribution,Engine::sampling> {
public:
 static bool enabled(const Policy& policy){return policy.enabled("0172");}
 // Exact binary32 reference for the device table interpreter and indexed RNG.
 static std::vector<std::uint32_t> reference(std::uint32_t qubits,std::span<const std::uint32_t> topology,std::span<const Real> probabilities,std::span<const Real> random,std::uint32_t shots,bool indexed,std::optional<std::uint64_t> seed,bool histogram){
  const std::size_t words=(qubits+31)/32,stride=words+1;
  std::vector<std::uint32_t> result(std::size_t(shots)*stride);
  constexpr std::uint64_t step=0x9e3779b97f4a7c15ULL;
  for(std::size_t shot=0;shot<shots;++shot){
   const auto base=shot*stride;std::size_t draw=0;
   std::uint64_t state=seed.value_or(0)+std::uint64_t(shot)*qubits*step;
   for(std::uint32_t remaining=qubits;remaining;--remaining){
    state+=step;const auto bit=remaining-1;const auto info=std::size_t(bit)*3;
    std::size_t node=1;
    for(std::uint32_t depth=0;depth<topology[info+1];++depth){
     const auto previous=topology[topology[info+2]+depth];node=node*2+((result[base+previous/32]>>(previous%32))&1u);
    }
    const auto p=probabilities[topology[info]+node];bool high=p==0;
    if(p>0 && p<1){
     Real u;
     if(seed){auto z=state;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;z^=z>>31;u=Real(z>>40)*0x1p-24f;}
     else u=random[shot*qubits+(indexed?qubits-remaining:draw)];
     high=u>=p;++draw;result[base+words]=1;
    }
    if(high)result[base+bit/32]|=1u<<(bit%32);
   }
   if(histogram)result[base+words]=1;
  }
  return result;
 }
};
}
