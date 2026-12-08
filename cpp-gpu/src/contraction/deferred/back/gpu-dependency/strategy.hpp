#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "contraction/deferred/back/gpu-uniform/strategy.hpp"
#include <algorithm>
#include <bit>
#include <numeric>
#include <unordered_map>
namespace carrier::optimization {
class GpuDependencyMemo final : public StageAction<Semantic::deferred,Engine::contraction> {
 bool enabled_;
public:
 std::vector<std::uint32_t> modes,offsets;
 std::uint64_t cache_bytes=0;
 bool enabled()const noexcept{return enabled_;}
 GpuDependencyMemo(const ConditionedComputeGraph& graph,const std::vector<std::uint32_t>& sizes,const std::vector<std::uint64_t>& slots,const std::vector<std::uint64_t>& full_bytes,const std::vector<bool>& uniform,std::uint32_t assignments,std::uint64_t batch,std::uint64_t limit,bool use_outer):enabled_(graph.optimizations.enabled("0095")){
  const auto nodes=sizes.size();
    const auto allowance=limit;
    modes.resize(nodes);offsets.resize(nodes,~0u);

    auto allocate=[&](std::size_t node,std::uint32_t mode,std::uint64_t bytes) {
        if(modes[node] || bytes>allowance-cache_bytes) return false;
        modes[node]=mode;offsets[node]=cache_bytes/16;cache_bytes+=bytes;return true;
    };
    if(use_outer) for(auto root:graph.roots) if(!modes[root] && !allocate(root,2,full_bytes[root])) throw std::logic_error("outer root cache reservation failed");
    if(!enabled_) return;
    for(std::size_t node=0;node<nodes;++node) if(uniform[node]) allocate(node,2,full_bytes[node]);
    std::vector<std::size_t> order(nodes);std::iota(order.begin(),order.end(),0);
    auto saved=[&](std::size_t node)->Integer {return Integer(assignments-std::min<std::uint64_t>(assignments,slots[node]))*sizes[node]*(node<graph.inputs.size()?1:2*graph.steps[node-graph.inputs.size()].inputs.size());};
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return saved(a)*full_bytes[b]>saved(b)*full_bytes[a];});
    // For a scalar query, keep small lane-local steps fused. In key batches
    // their complete tables also amortize work over repeated boundary queries.
    for(auto node:order) if(slots[node]<assignments && (graph.key_count>1 || sizes[node]>128)) allocate(node,2,full_bytes[node]);
    for(auto node:order) if(!uniform[node]) allocate(node,1,std::uint64_t(sizes[node])*batch*16);
 }
 template<class Dependencies,class Slots,class Representatives,class Changed,class Patterns,class Filled,class Tags>
 void restore(bool same,const Dependencies& dependencies,const Slots& slots,const Representatives& representatives,const Changed& changed,const Patterns& previous_patterns,const Filled& previous_filled,const Tags& previous_tags,std::size_t batch,Filled& filled,Tags& tags)const{
  // Outer root tables are mandatory outputs, not optional cross-query memo.
  // OFF always regenerates them; duplicate writes within one wave still need a single writer.
  same=same && enabled_;
  const auto nodes=modes.size();
    filled=same?previous_filled:std::vector<std::vector<unsigned char>>(nodes);
    tags=same?previous_tags:std::vector<std::vector<std::uint32_t>>(nodes);
    for(std::size_t node=0;node<nodes;++node) {
        const auto cut_slots=std::size_t(1)<<std::popcount(dependencies[node]);
        if(modes[node]==2 && !same) filled[node].resize(slots[node]);
        if(modes[node]==1 && !same) tags[node].resize(batch,~0u);
        for(std::size_t group=0;group<representatives[node].size();++group) {
            const auto key=representatives[node][group];
            const bool valid=same && !changed[node][key] && previous_patterns[node][key]==group;
            if(valid) continue;
            if(modes[node]==2) std::fill_n(filled[node].begin()+group*cut_slots,cut_slots,0);
            if(modes[node]==1) for(auto& tag:tags[node]) if(tag!=~0u && tag/cut_slots==group) tag=~0u;
        }
    }
 }
 template<class Dependencies,class Patterns,class Uniform,class Sizes,class Needed,class LaneAt>
 void actions(const Dependencies& dependencies,const Patterns& patterns,const Uniform& uniform,const Sizes& sizes,const Needed& needed,bool use_outer,std::size_t begin_ordinal,std::size_t active,std::size_t batch,std::size_t actions,LaneAt lane_at,std::vector<std::uint32_t>& meta,std::vector<std::vector<unsigned char>>& filled,std::vector<std::vector<std::uint32_t>>& tags,std::uint64_t& cache_hits,std::uint64_t& reused_cells)const{
  const auto nodes=modes.size();
            auto slot_at=[&](std::size_t node,auto lane) {std::uint32_t value=0,bit=0;for(auto bits=dependencies[node];bits;bits&=bits-1,++bit) if(lane.assignment&(1u<<std::countr_zero(bits))) value|=1u<<bit;return value+(patterns[node][lane.key]<<std::popcount(dependencies[node]));};
            for(std::size_t node=0;node<nodes;++node) {
                const auto node_active=GpuUniformLanes::lanes(uniform[node],active);
                std::vector<std::uint32_t> previous;std::unordered_map<std::uint32_t,std::uint32_t> stable;
                if(modes[node]==1) {
                    previous=tags[node];
                    for(std::size_t lane=0;lane<node_active;++lane) {const auto tag=slot_at(node,lane_at(begin_ordinal+lane));if(previous[lane]==tag) stable.try_emplace(tag,lane);}
                }
                for(std::size_t lane=0;lane<node_active;++lane) {
                    const auto info=lane_at(begin_ordinal+lane);auto& action=meta[actions+node*batch+lane];
                    // Uniform nodes can feed another root in the same wave: always fill
                    // their single row, regardless of the current root's ancestor mask.
                    if(use_outer && !uniform[node] && !needed[info.root][node]) {action=~0u;continue;}
                    const auto slot=slot_at(node,info);
                    if(modes[node]==2) {
                        action=slot<<1;
                        if(filled[node][slot]) {action|=1;if(enabled_){++cache_hits;reused_cells+=sizes[node];}}
                        else filled[node][slot]=1; // exactly one writer for this slot
                    } else if(modes[node]==1) {
                        if(previous[lane]==slot) action=lane+1;
                        else if(auto found=stable.find(slot);found!=stable.end()) action=found->second+1;
                        if(action) {if(enabled_){++cache_hits;reused_cells+=sizes[node];}}tags[node][lane]=slot;
                    }
                }
            }
 }
};
}
