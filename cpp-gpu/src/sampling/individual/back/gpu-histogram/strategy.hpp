#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <bit>
namespace carrier::optimization {
class GpuHistogram final : public StageAction<Semantic::individual,Engine::sampling> {
public:
 const bool compact;
 const std::uint32_t slots;
 GpuHistogram(const Policy& policy,bool requested,std::uint32_t shots):compact(requested && policy.enabled("0062") && shots>=2048),slots(slot_count(compact,shots)){}
 static std::uint32_t slot_count(bool compact,std::uint32_t shots){
  if(compact && shots>(1u<<30))throw GpuUnavailable("GPU histogram exceeds shader address range");
  return compact?std::bit_ceil(shots*2):0;
 }
 static std::size_t packed_bytes(std::uint32_t distinct,std::uint32_t shots,std::uint32_t qubits){
  if(!distinct || distinct>shots)throw std::runtime_error("invalid GPU histogram size");
  return std::size_t(distinct)*((qubits+31)/32+1)*4;
 }
 static void unit_counts(std::vector<std::uint32_t>& rows,std::uint32_t qubits){
  for(std::size_t i=(qubits+31)/32;i<rows.size();i+=(qubits+31)/32+1)rows[i]=1;
 }
 template<class Counts>
 static void merge(const std::vector<std::uint32_t>& rows,std::uint32_t qubits,Counts& counts){
  const auto width=(qubits+31)/32;
  for(std::size_t i=0;i<rows.size();i+=width+1){
   Integer key;import_bits(key,rows.begin()+i,rows.begin()+i+width,32,false);counts[key]+=rows[i+width];
  }
 }
};
}
