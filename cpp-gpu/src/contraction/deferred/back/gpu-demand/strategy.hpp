#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <algorithm>
#include <limits>
namespace carrier::optimization {
class GpuDemand final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
 std::uint64_t slice_bytes_,capacity_,bank_lanes_;
public:
 std::uint64_t batch;
 GpuDemand(const Policy& policy,std::uint64_t total,std::uint64_t slice_bytes,std::uint64_t base_words,std::uint64_t nodes,bool outer,std::uint64_t limit,std::uint64_t arena_budget=0):enabled_(policy.enabled("0094")),slice_bytes_(slice_bytes){
  const auto word_limit=std::min<std::uint64_t>(limit/4,std::numeric_limits<std::uint32_t>::max());
  if(base_words>=word_limit)throw GpuUnavailable("GPU graph metadata exceeds device storage binding size");
  if(!slice_bytes || !nodes)throw GpuUnavailable("GPU device buffers cannot hold one query lane");
  const auto metadata_lanes=(word_limit-base_words)/(nodes+(outer?2:0));
  bank_lanes_=limit/slice_bytes;
  if(!bank_lanes_)throw GpuUnavailable("GPU device buffer cannot hold one query lane");
  // OFF retains the original single-buffer allocation contract.
  capacity_=std::min<std::uint64_t>({(enabled_ && arena_budget?arena_budget:limit)/slice_bytes,65535,metadata_lanes});
  batch=std::min(total,capacity_);
  if(!batch)throw GpuUnavailable("GPU device buffers cannot hold one query lane");
 }
 std::uint64_t arena_bytes()const{return slice_bytes_*(enabled_?batch:capacity_);}
 std::uint64_t bank_lanes()const{return bank_lanes_;}
 std::uint64_t banks()const{return (batch+bank_lanes_-1)/bank_lanes_;}
 std::uint64_t bank_bytes(std::uint64_t bank)const{
  const auto lanes=enabled_?batch:capacity_;
  if(bank*bank_lanes_>=lanes)return 0;
  return std::min(bank_lanes_,lanes-bank*bank_lanes_)*slice_bytes_;
 }
 std::uint64_t cache_bytes(std::uint64_t required)const{
  return std::max<std::uint64_t>(16,enabled_?required:std::max(required,arena_bytes()));
 }
 template<class Reserve>
 void reserve(std::uint64_t cache,std::uint64_t outer,Reserve allocate)const{
  allocate(0,cache_bytes(cache));allocate(1,arena_bytes());allocate(2,outer);
 }
};
}
