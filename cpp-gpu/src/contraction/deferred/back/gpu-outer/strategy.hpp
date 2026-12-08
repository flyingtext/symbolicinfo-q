#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include <algorithm>
#include <array>
#include <bit>
namespace carrier::optimization {
class GpuOuterContraction final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 std::vector<std::size_t> lane_ends;
 std::vector<std::vector<unsigned char>> needed;
 bool use_outer=false;
 std::uint64_t outer_bytes=16,mandatory=0;
 template<class Dependencies,class Slots,class Bytes>
 GpuOuterContraction(const ConditionedComputeGraph& graph,const Dependencies& dependencies,const Slots& slots,const Bytes& full_bytes,
                     std::uint64_t slices,std::uint64_t assignments,std::uint64_t binding_limit) {
  if(!graph.optimizations.enabled("0096"))return;
  const auto nodes=graph.inputs.size()+graph.steps.size();
    if(graph.outer) {
        std::uint32_t covered=0;std::uint64_t jobs=0;
        for(auto root:graph.roots) {covered|=dependencies[root];jobs+=slots[root];mandatory+=full_bytes[root];}
        outer_bytes=std::uint64_t(graph.outer->cells)*graph.key_count*16;
        use_outer=graph.key_count<=65535 && covered==slices-1 && jobs<assignments && outer_bytes<=binding_limit &&
            mandatory<=binding_limit;
        if(use_outer) {
            for(std::size_t r=0;r<graph.roots.size();++r) {
                const auto root=graph.roots[r];std::vector<unsigned char> live(nodes);live[root]=1;
                for(std::size_t i=graph.steps.size();i-->0;) if(live[graph.inputs.size()+i]) for(auto input:graph.steps[i].inputs) live[input.node]=1;
                needed.push_back(std::move(live));
                lane_ends.push_back((lane_ends.empty()?0:lane_ends.back())+slots[root]);
            }
        }
    }
    if(!use_outer) {outer_bytes=16;mandatory=0;}
 }
 template<class Lane,class Dependencies,class Representatives>
 Lane lane(std::size_t ordinal,const ConditionedComputeGraph& graph,const Dependencies& dependencies,const Representatives& representatives,
           const ConditioningSchedule& schedule) const {
        const auto r=std::upper_bound(lane_ends.begin(),lane_ends.end(),ordinal)-lane_ends.begin();
        const auto root=graph.roots[r];const auto width=std::popcount(dependencies[root]);
        const auto local=ordinal-(r?lane_ends[r-1]:0);const auto row=std::uint32_t(local)&((1u<<width)-1);
        auto bits=dependencies[root],gray=schedule.ordinal(row);std::uint32_t assignment=0;
        for(unsigned bit=0;bits;bits&=bits-1,++bit) if((gray>>bit)&1) assignment|=1u<<std::countr_zero(bits);
        return Lane{assignment,representatives[root][local>>width],std::uint32_t(r)};
 }
 template<class Command> void dispatch(const ConditionedComputeGraph& graph,Command command) const {
  if(!use_outer)return;
            for(std::size_t i=0;i<graph.outer->steps.size();++i) {
                const auto groups=(graph.outer->steps[i].size+127)/128;
                command(3,std::min(65535u,groups),graph.key_count,(groups+65534)/65535,{0,0,0,0,0,0,std::uint32_t(graph.outer->inputs.size()+i),0});
            }
            command(4,(graph.key_count+127)/128,1,1,{});
 }
 template<class Cpu,class Dependencies,class Patterns,class Filled,class Offsets,class LaneAt,class Write>
 static std::size_t upload(const Cpu& cpu,const ConditionedComputeGraph& graph,const Dependencies& dependencies,const Patterns& patterns,
                           Filled& filled,const Offsets& offsets,LaneAt lane_at,Write write) {
  std::size_t bytes=0;
                struct Upload {std::uint32_t offset;std::array<Real,4> value;};
                std::vector<Upload> uploads;uploads.reserve(cpu.rows.size());
                for(const auto& row:cpu.rows) {
                    const auto lane=lane_at(row.ordinal);const auto root=graph.roots[lane.root];
                    std::uint32_t index=0,bit=0;
                    for(auto bits=dependencies[root];bits;bits&=bits-1,++bit) if(lane.assignment&(1u<<std::countr_zero(bits))) index|=1u<<bit;
                    index+=patterns[root][lane.key]<<std::popcount(dependencies[root]);
                    filled[root][index]=1;
                    uploads.push_back({offsets[root]+index,{row.value.value.real,row.value.value.imag,Real(row.value.exponent),0}});
                }
                std::sort(uploads.begin(),uploads.end(),[](const auto& a,const auto& b){return a.offset<b.offset;});
                for(std::size_t first=0;first<uploads.size();) {
                    auto end=first+1;while(end<uploads.size() && uploads[end].offset==uploads[end-1].offset+1) ++end;
                    std::vector<std::array<Real,4>> values;values.reserve(end-first);
                    for(auto i=first;i<end;++i) values.push_back(uploads[i].value);
                    write(std::size_t(uploads[first].offset)*16,values);
                    bytes+=values.size()*16;first=end;
                }
  return bytes;
 }
};
}
