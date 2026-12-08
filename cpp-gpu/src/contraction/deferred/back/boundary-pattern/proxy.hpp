#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "contraction/deferred/back/gpu-uniform/strategy.hpp"
#include <bit>
#include <map>
namespace carrier::optimization {
// Intern local input patterns; child identities preserve shared work between keys.
class GpuKeyPatterns final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 std::vector<bool> varying,uniform;
 std::vector<std::vector<unsigned char>> changed;
 std::vector<std::vector<std::uint32_t>> patterns,representatives;
 std::vector<std::uint64_t> slots,full_bytes;
 GpuKeyPatterns(const ConditionedComputeGraph& graph,const std::vector<std::uint32_t>& rows,const std::vector<std::uint32_t>& previous_rows,const std::vector<std::uint32_t>& sizes,const std::vector<std::uint32_t>& dependencies,const GpuUniformLanes& uniform_strategy){
  const bool share=graph.optimizations.enabled("0147");
  const auto nodes=sizes.size();varying.resize(nodes);uniform.resize(nodes);
  changed.resize(nodes,std::vector<unsigned char>(graph.key_count));
  patterns.resize(nodes);representatives.resize(nodes);slots.resize(nodes);full_bytes.resize(nodes);
    for(std::size_t node=0;node<nodes;++node) {
        std::map<std::vector<std::uint32_t>,std::uint32_t> groups;
        patterns[node].resize(graph.key_count);
        for(std::size_t key=0;key<graph.key_count;++key) {
            std::vector<std::uint32_t> identity;
            if(node<graph.inputs.size()) {
                const auto index=key*graph.inputs.size()+node;
                identity.push_back(rows[index]);
                varying[node]=varying[node] || rows[index]!=rows[node];
                changed[node][key]=previous_rows.size()!=rows.size() || rows[index]!=previous_rows[index];
            } else for(auto input:graph.steps[node-graph.inputs.size()].inputs) {
                identity.push_back(patterns[input.node][key]);
                varying[node]=varying[node] || varying[input.node];
                changed[node][key]|=changed[input.node][key];
            }
            if(!share){patterns[node][key]=key;representatives[node].push_back(key);continue;}
            auto [entry,inserted]=groups.try_emplace(std::move(identity),groups.size());
            patterns[node][key]=entry->second;
            if(inserted) representatives[node].push_back(key);
        }
        const auto pattern_count=share?groups.size():graph.key_count;
        uniform[node]=uniform_strategy.uniform(dependencies[node],varying[node]);
        slots[node]=(std::uint64_t(1)<<std::popcount(dependencies[node]))*pattern_count;
        full_bytes[node]=slots[node]*sizes[node]*16;
    }
 }
};
}
