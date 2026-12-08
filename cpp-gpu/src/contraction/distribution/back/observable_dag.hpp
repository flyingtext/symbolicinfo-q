#pragma once
#include "carrier/common/execution/resident_compute.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include <cstring>
#include <map>
namespace carrier::observable {
// Back consumes an already lowered DAG. It does not recognize circuit gates.
// Topology, coefficients and prefix values remain resident between requests.
class DeviceDag {
    std::shared_ptr<ResidentProgram> program;
    std::array<std::shared_ptr<ResidentBuffer>,3> buffers;
    std::vector<std::uint32_t> last_metadata;
    std::vector<Real> last_coefficients;
    std::size_t resident_nodes=0;
    static std::size_t aligned(std::size_t n){return (n+3)&~std::size_t(3);}
    bool reserve(unsigned slot,std::size_t bytes){
        bytes=std::max<std::size_t>(4,aligned(bytes));
        if(buffers[slot] && buffers[slot]->bytes>=bytes)return false;
        std::size_t capacity=4;while(capacity<bytes)capacity*=2;
        buffers[slot]=ResidentCompute::allocate(capacity);
        if(slot==0)last_metadata.clear();
        if(slot==1)last_coefficients.clear();
        return true;
    }
    template<class T> void upload(unsigned slot,const std::vector<T>& source){
        std::vector<std::byte> bytes(aligned(source.size()*sizeof(T)));
        if(!source.empty())std::memcpy(bytes.data(),source.data(),source.size()*sizeof(T));
        ResidentCompute::upload(buffers[slot],0,bytes);
    }
public:
    void invalidate(){resident_nodes=0;last_metadata.clear();last_coefficients.clear();}
    template<class Nodes>
    std::optional<std::vector<Real>> evaluate(const Nodes& nodes,const std::vector<std::size_t>& roots,ObservableStatistics& stats){
        try {
            if(!program)program=ResidentCompute::program(R"wgsl(

struct Params {data:array<vec4<u32>,16>};
@group(0) @binding(0) var<storage,read_write> topology:array<u32>;
@group(0) @binding(1) var<storage,read_write> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read_write> values:array<f32>;
@group(0) @binding(3) var<uniform> params:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let lane=id.x;let p=params.data[0];if(lane>=p.y){return;}
 let node=topology[p.x+lane];
 if(p.w==1u){values[p.z+lane]=values[node];return;}
 let offset=topology[3u*node];let count=topology[3u*node+1u];
 var result=coefficients[topology[3u*node+2u]];
 for(var j=0u;j<count;j++){let edge=offset+2u*j;
  let product=coefficients[topology[edge+1u]]*values[topology[edge]];
  result=result+product;
 }
 values[node]=result;
}
)wgsl","main");
            bool values_rebuilt=reserve(2,(nodes.size()+roots.size())*sizeof(Real));
            if(values_rebuilt)resident_nodes=0;
            std::vector<std::uint32_t> metadata(nodes.size()*3);
            std::vector<Real> coefficients;
            std::map<std::size_t,std::vector<std::uint32_t>> waves;
            for(std::size_t i=0;i<nodes.size();++i){
                metadata[3*i]=metadata.size();metadata[3*i+1]=nodes[i].edges.size();metadata[3*i+2]=coefficients.size();
                coefficients.push_back(nodes[i].constant.real());
                for(const auto& [child,c]:nodes[i].edges){metadata.push_back(child);metadata.push_back(coefficients.size());coefficients.push_back(c.real());}
                if(i>=resident_nodes)waves[nodes[i].depth].push_back(i);
            }
            std::vector<ResidentDispatch> commands;
            auto dispatch=[&](std::size_t start,std::size_t size,bool gather){
                ResidentDispatch cmd;cmd.program=program;cmd.parameters[0]=start;cmd.parameters[1]=size;
                cmd.parameters[2]=nodes.size();cmd.parameters[3]=gather?1:0;cmd.groups[0]=(size+63)/64;
                commands.push_back(std::move(cmd));
            };
            for(const auto& [depth,ids]:waves){
                auto offset=metadata.size();metadata.insert(metadata.end(),ids.begin(),ids.end());dispatch(offset,ids.size(),false);
            }
            const auto offset=metadata.size();for(auto root:roots)metadata.push_back(root);dispatch(offset,roots.size(),true);
            const bool meta_rebuilt=reserve(0,metadata.size()*sizeof(std::uint32_t));
            const bool coeff_rebuilt=reserve(1,coefficients.size()*sizeof(Real));
            if(meta_rebuilt || metadata!=last_metadata){upload(0,metadata);last_metadata=std::move(metadata);++stats.gpu_uploads;}
            if(coeff_rebuilt || coefficients!=last_coefficients){upload(1,coefficients);last_coefficients=std::move(coefficients);++stats.gpu_uploads;}
            for(auto& cmd:commands)cmd.buffers=buffers;
            ResidentCompute::submit(commands);++stats.gpu_batches;
            // One aligned readback for all requested Z/ZZ, including odd f16 rows.
            const auto begin=(nodes.size()*sizeof(Real))&~std::size_t(3);
            const auto end=aligned((nodes.size()+roots.size())*sizeof(Real));
            auto bytes=ResidentCompute::download(buffers[2],begin,end-begin);++stats.gpu_readbacks;
            std::vector<Real> result(roots.size());
            std::memcpy(result.data(),bytes.data()+nodes.size()*sizeof(Real)-begin,roots.size()*sizeof(Real));
            resident_nodes=nodes.size();return result;
        } catch(const GpuUnavailable&){
            resident_nodes=0;
            if(is_gpu_backend(ComputeExecutor::selected()))throw;
            return {};
        } catch(const std::length_error&){resident_nodes=0;return {};}
    }
};
}
