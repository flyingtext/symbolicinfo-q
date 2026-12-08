#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <limits>
namespace carrier::optimization {
class DeviceBufferBudget final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
public:
 static std::size_t scope_limit(ComputeBackend backend){return is_gpu_backend(backend)?24:22;}
 explicit DeviceBufferBudget(const Policy& policy):enabled_(policy.enabled("0066")){}
 std::size_t limit(std::size_t actual)const{return enabled_?actual:std::min(actual,std::size_t(128)*1024*1024);}
 std::size_t allowance(std::size_t host,ComputeBackend backend,bool explicit_host,std::size_t actual)const{
  return enabled_ && backend==ComputeBackend::gpu && !explicit_host?std::max(host,actual/2):host;
 }
 bool fits(std::size_t cells,std::size_t host,ComputeBackend backend,std::size_t actual)const{
  return cells<=host/sizeof(Complex) && (backend==ComputeBackend::cpu || !actual || cells<=limit(actual)/16);
 }
 std::size_t phase_chunk(std::size_t size,std::size_t actual,const char* setting)const{
  const auto bound=limit(actual);
  auto cells=std::min(size,std::bit_floor(bound/sizeof(Complex)));
  if(setting){char* end=nullptr;const auto mib=std::strtoull(setting,&end,10);
   if(end!=setting && !*end && mib && mib<=bound/(1024*1024))cells=std::min(cells,std::bit_floor(std::size_t(mib)*1024*1024/sizeof(Complex)));
  }
  if(!cells || size>std::numeric_limits<std::uint32_t>::max())throw GpuUnavailable("GPU phase batch exceeds device storage/index capacity");
  return cells;
 }
 bool dense_fits(std::size_t values,std::size_t words,std::size_t outputs,std::size_t actual)const{
  const auto bound=limit(actual);return values<=bound/sizeof(Complex) && words<=bound/4 && outputs<=bound/sizeof(Complex);
 }
};
}
