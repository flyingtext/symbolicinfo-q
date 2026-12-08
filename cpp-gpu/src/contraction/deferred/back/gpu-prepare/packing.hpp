#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include <algorithm>
#include <bit>
#include <limits>
namespace carrier::optimization {
struct PackedConditionedGraph {
    std::vector<std::uint32_t> dependencies,sizes;
    std::vector<std::uint32_t> meta;
    std::vector<std::pair<std::uint32_t,std::uint32_t>> blocks;
};
inline PackedConditionedGraph pack_sliced_graph(const ConditionedComputeGraph& graph) {
    const auto count=graph.inputs.size()+graph.steps.size();
    if(!graph.key_count || graph.inputs.empty() || graph.roots.empty() || !graph.cells || graph.cut_count>31 || graph.constants.empty())
        throw std::invalid_argument("Invalid sliced GPU graph shape");
    if(count>(std::numeric_limits<std::uint32_t>::max()-16)/13)
        throw GpuUnavailable("GPU node metadata exceeds shader address range");
    PackedConditionedGraph packed;auto& m=packed.meta;m.resize(16+count*13);
    m[0]=graph.inputs.size();m[1]=graph.steps.size();m[2]=graph.cells;m[3]=graph.cut_count;m[5]=graph.roots.size();
    m[6]=graph.key_count;packed.dependencies.resize(count);packed.sizes.resize(count);
    std::vector<std::uint32_t> offsets(count),sizes(count);
    std::vector<std::size_t> last(count);
    for(std::size_t i=0;i<graph.steps.size();++i) for(const auto& input:graph.steps[i].inputs) {
        if(input.node>=graph.inputs.size()+i) throw std::invalid_argument("GPU sliced input is not topologically ordered");
        last[input.node]=graph.inputs.size()+i;
    }
    for(auto root:graph.roots) {
        if(root>=count) throw std::invalid_argument("Invalid sliced GPU root");
        last[root]=count;
    }
    auto projection=[&](const ConditionedProjection& p,std::uint32_t dimension,std::uint32_t source,std::uint32_t fixed=0) {
        if(p.low.size()!=std::min(2048u,dimension) || p.high.size()!=std::max(1u,dimension/2048))
            throw std::invalid_argument("Invalid sliced GPU projection size");
        auto all=fixed;for(auto x:p.low) all|=x;for(auto x:p.high) all|=x;
        if(all>=source) throw std::invalid_argument("GPU sliced projection exceeds source");
        if(m.size()+p.low.size()+p.high.size()>std::numeric_limits<std::uint32_t>::max()) throw GpuUnavailable("GPU projection metadata exceeds shader address range");
        const auto low=std::uint32_t(m.size());m.insert(m.end(),p.low.begin(),p.low.end());
        const auto high=std::uint32_t(m.size());m.insert(m.end(),p.high.begin(),p.high.end());
        return std::pair(low,high);
    };
    for(std::size_t node=0;node<count;++node) {
        const auto base=16+node*13;
        const bool initial=node<graph.inputs.size();
        const auto output=initial?graph.inputs[node].output:graph.steps[node-graph.inputs.size()].output;
        const auto size=initial?graph.inputs[node].size:graph.steps[node-graph.inputs.size()].size;
        if(!std::has_single_bit(size) || size>(1U<<30) || std::uint64_t(output)+size>graph.cells)
            throw std::invalid_argument("Invalid sliced GPU tensor interval");
        for(std::size_t i=0;i<node;++i) {
            const bool overlap=std::uint64_t(output)<std::uint64_t(offsets[i])+sizes[i] && std::uint64_t(offsets[i])<std::uint64_t(output)+size;
            if(overlap && (initial || last[i]>=node)) throw std::invalid_argument("GPU sliced arena aliases a live tensor");
        }
        offsets[node]=output;sizes[node]=size;packed.sizes[node]=size;m[base]=output;m[base+1]=size;
        if(initial) {
            const auto& input=graph.inputs[node];
            if(!input.constant_size || (graph.constant_rows.empty() && std::uint64_t(input.constant)+input.constant_size>graph.constants.size()))
                throw std::invalid_argument("Invalid sliced GPU constant interval");
            std::uint32_t fixed=0;m[base+6]=m.size();m[base+7]=input.cuts.size();
            for(auto [cut,bit]:input.cuts) {
                if(cut>=graph.cut_count || bit>=31) throw std::invalid_argument("Invalid GPU slice bit");
                fixed|=1u<<bit;packed.dependencies[node]|=1u<<cut;m.push_back(cut);m.push_back(bit);
            }
            const auto [lo,hi]=projection(input.projection,size,input.constant_size,fixed);
            m[base+3]=m.size();m.push_back(lo);m.push_back(hi);m[base+5]=input.constant;
        } else {
            const auto& step=graph.steps[node-graph.inputs.size()];
            if(step.axis>unsigned(std::countr_zero(size)) || step.inputs.empty())
                throw std::invalid_argument("Invalid sliced GPU contraction");
            m[base+2]=step.axis;m[base+4]=step.inputs.size();m[base+3]=m.size();
            const auto operands=m.size();m.resize(m.size()+step.inputs.size()*3);
            for(std::size_t i=0;i<step.inputs.size();++i) {
                const auto& input=step.inputs[i];const auto [lo,hi]=projection(input.projection,size*2,sizes[input.node]);
                packed.dependencies[node]|=packed.dependencies[input.node];m[operands+i*3]=input.node;m[operands+i*3+1]=lo;m[operands+i*3+2]=hi;
            }
        }
    }
    for(auto root:graph.roots) if(sizes[root]!=1) throw std::invalid_argument("Sliced GPU root must be scalar");
    m[4]=m.size();m.insert(m.end(),graph.roots.begin(),graph.roots.end());
    if(graph.outer) {
        const auto& outer=*graph.outer;
        if(!outer.cells || outer.inputs!=graph.roots || outer.offsets.size()!=outer.inputs.size() || outer.sizes.size()!=outer.inputs.size() || outer.roots.empty())
            throw std::invalid_argument("Invalid outer GPU graph");
        const auto base=m.size();m[8]=base;m.resize(base+8);
        const auto total=outer.inputs.size()+outer.steps.size();
        m[base]=outer.cells;m[base+1]=outer.inputs.size();m[base+2]=outer.steps.size();m[base+4]=outer.roots.size();m[base+5]=m.size();
        const auto entries=m.size();m.resize(entries+total*8);
        std::vector<std::uint32_t> sizes(total),offsets(total);std::vector<std::size_t> last(total);
        for(std::size_t i=0;i<outer.steps.size();++i) for(const auto& input:outer.steps[i].inputs) {
            if(input.node>=outer.inputs.size()+i) throw std::invalid_argument("Outer GPU inputs must be topological");
            last[input.node]=outer.inputs.size()+i;
        }
        for(auto root:outer.roots) {if(root>=total) throw std::invalid_argument("Invalid outer root");last[root]=total;}
        for(std::size_t node=0;node<total;++node) {
            const bool input=node<outer.inputs.size();const auto b=entries+node*8;
            const auto size=input?outer.sizes[node]:outer.steps[node-outer.inputs.size()].size;
            const auto offset=input?outer.offsets[node]:outer.steps[node-outer.inputs.size()].output;
            if(!std::has_single_bit(size) || size>(1u<<30) || std::uint64_t(offset)+size>outer.cells) throw std::invalid_argument("Invalid outer tensor interval");
            for(std::size_t j=0;j<node;++j) if((input || last[j]>=node) && std::uint64_t(offset)<std::uint64_t(offsets[j])+sizes[j] && std::uint64_t(offsets[j])<std::uint64_t(offset)+size) throw std::invalid_argument("Outer arena aliases live input");
            sizes[node]=size;offsets[node]=offset;m[b]=offset;m[b+1]=size;
            if(input) {
                if(size!=(1u<<std::popcount(packed.dependencies[outer.inputs[node]]))) throw std::invalid_argument("Outer table does not cover root dependencies");
                m[b+5]=outer.inputs[node];
            } else {
                const auto& step=outer.steps[node-outer.inputs.size()];
                if(step.axis>unsigned(std::countr_zero(size)) || step.inputs.empty()) throw std::invalid_argument("Invalid outer contraction");
                m[b+2]=step.axis;m[b+3]=m.size();m[b+4]=step.inputs.size();
                const auto inputs=m.size();m.resize(inputs+step.inputs.size()*3);
                for(std::size_t j=0;j<step.inputs.size();++j) {
                    const auto& operand=step.inputs[j];const auto [lo,hi]=projection(operand.projection,size*2,sizes[operand.node]);
                    m[inputs+j*3]=operand.node;m[inputs+j*3+1]=lo;m[inputs+j*3+2]=hi;
                }
            }
        }
        for(auto root:outer.roots) if(sizes[root]!=1) throw std::invalid_argument("Outer root is not scalar");
        m[base+3]=m.size();m.insert(m.end(),outer.roots.begin(),outer.roots.end());
    }
    return packed;
}
}
