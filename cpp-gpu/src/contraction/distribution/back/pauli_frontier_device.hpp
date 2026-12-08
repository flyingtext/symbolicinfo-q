#pragma once
#include "contraction/distribution/back/pauli_frontier.hpp"
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/execution/resident_compute.hpp"
#include <cstring>
namespace carrier::observable {
// Ping-pong complete Pauli boundary; operation history is retired after a batch.
class DeviceFrontier {
    std::shared_ptr<ResidentProgram> program;
    std::array<std::shared_ptr<ResidentBuffer>,3> buffers;
    std::size_t coefficient_capacity=0;
    unsigned source=0,cells=0;
    bool initialized=false;
    std::vector<Real> last_coefficients;
    std::vector<unsigned> last_roots;
    static std::size_t aligned(std::size_t n){return (n+3)&~std::size_t(3);}
    template<class T> void upload(unsigned slot,const std::vector<T>& data){
        if(data.empty())return;
        std::vector<std::byte> bytes(aligned(data.size()*sizeof(T)));
        std::memcpy(bytes.data(),data.data(),data.size()*sizeof(T));ResidentCompute::upload(buffers[slot],0,bytes);
    }
public:
    bool resident()const{return initialized;}
    void invalidate(){initialized=false;}
    void synchronize(PauliFrontier& host){
        if(!initialized)return;
        auto data=ResidentCompute::download(buffers[2],source*sizeof(Real),cells*sizeof(Real));
        std::memcpy(host.values.data(),data.data(),cells*sizeof(Real));
    }
    std::vector<Real> evaluate(PauliFrontier& host,const std::vector<PauliUpdate>& updates,const std::vector<unsigned>& roots,ObservableStatistics& stats,const std::vector<std::size_t>& cuts={}){
        if(!program){static const auto shared_program=ResidentCompute::program(R"wgsl(

struct Params {data:array<vec4<u32>,16>};
@group(0) @binding(0) var<storage,read_write> roots:array<u32>;
@group(0) @binding(1) var<storage,read_write> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read_write> values:array<f32>;
@group(0) @binding(3) var<uniform> params:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let code=id.x;let p=params.data[0];let s=params.data[1];let t=params.data[2];if(code>=p.y){return;}
 if(p.x==4u){values[p.w+code]=values[p.z+roots[code]];return;}
 var value=f32(0.0);
 if(p.x==1u){
  var local=(code>>(2u*s.x))&3u;var cleared=code&~(3u<<(2u*s.x));var count=4u;
  if(s.z==2u){local|=((code>>(2u*s.y))&3u)<<2u;cleared&=~(3u<<(2u*s.y));count=16u;}
  for(var child=0u;child<count;child++){
   let c=coefficients[s.w+local*count+child];if(c==f32(0.0)){continue;}
   var input_index=cleared|((child&3u)<<(2u*s.x));if(s.z==2u){input_index|=(child>>2u)<<(2u*s.y);}
   let product=c*values[p.z+input_index];value=value+product;
  }
 }else if(p.x==2u){
  var exponent=0u;for(var q=0u;q<t.z;q++){if(((t.x>>q)&1u)==0u){continue;}let local=(code>>(2u*q))&3u;if(local==1u){exponent+=1u;}if(local==2u){exponent+=3u;}}
  if((exponent&1u)==0u){value=values[p.z+code];}
  else{var other=coefficients[s.w+1u]*values[p.z+(code^t.w)];if((exponent&3u)==3u){other=-other;}let first=coefficients[s.w]*values[p.z+code];value=first+other;}
 }else{
  value=f32(1.0);for(var q=0u;q<t.z;q++){if(((t.x>>q)&1u)==0u){continue;}let local=(code>>(2u*q))&3u;
   if(local==1u || local==2u){value=f32(0.0);break;}if(local==3u && ((t.y>>q)&1u)!=0u){value=-value;}
  }
  value=value*values[p.z+(code&~t.w)];
 }
 values[p.w+code]=value;
}
)wgsl","main");program=shared_program;}
        cells=host.values.size();
        if(!buffers[0])buffers[0]=ResidentCompute::allocate(262144*sizeof(unsigned));
        if(!buffers[2])buffers[2]=ResidentCompute::allocate((2*cells+262144)*sizeof(Real));
        if(!initialized){source=0;upload(2,host.values);++stats.gpu_uploads;}
        std::vector<Real> coefficients;std::vector<ResidentDispatch> commands;
        unsigned current=source;
        const auto boundaries=cuts.empty()?std::vector<std::size_t>{updates.size()}:cuts;
        const auto output_count=roots.size()*boundaries.size();
        std::size_t stage=0,applied=0;
        const auto gather_ready=[&]{
            while(stage<boundaries.size() && boundaries[stage]==applied){
                if(!roots.empty()){
                    ResidentDispatch gather;gather.program=program;gather.parameters[0]=4;gather.parameters[1]=roots.size();
                    gather.parameters[2]=current;gather.parameters[3]=2*cells+stage*roots.size();
                    gather.groups[0]=(roots.size()+63)/64;commands.push_back(std::move(gather));
                }
                ++stage;
            }
        };
        gather_ready();
        for(const auto& step:updates){
            ResidentDispatch cmd;cmd.program=program;
            cmd.parameters[0]=step.kind;cmd.parameters[1]=cells;cmd.parameters[2]=current;cmd.parameters[3]=current==0?cells:0;
            cmd.parameters[4]=step.a;cmd.parameters[5]=step.b;cmd.parameters[6]=step.width;cmd.parameters[7]=coefficients.size();
            cmd.parameters[8]=step.mask;cmd.parameters[9]=step.basis;cmd.parameters[10]=host.qubits;cmd.parameters[11]=pauli_flip(step.mask,host.qubits);
            coefficients.insert(coefficients.end(),step.coefficients.begin(),step.coefficients.end());
            cmd.groups[0]=(cells+63)/64;current=cmd.parameters[3];commands.push_back(std::move(cmd));
            ++applied;gather_ready();
        }
        const auto bytes=std::max<std::size_t>(4,aligned(coefficients.size()*sizeof(Real)));
        if(bytes>coefficient_capacity){std::size_t capacity=4;while(capacity<bytes)capacity*=2;buffers[1]=ResidentCompute::allocate(capacity);coefficient_capacity=capacity;last_coefficients.clear();}
        if(!coefficients.empty() && coefficients!=last_coefficients){upload(1,coefficients);last_coefficients=std::move(coefficients);++stats.gpu_uploads;}
        if(!roots.empty() && roots!=last_roots){upload(0,roots);last_roots=roots;++stats.gpu_uploads;}
        for(auto& cmd:commands)cmd.buffers=buffers;
        ResidentCompute::submit(commands);if(!commands.empty())++stats.gpu_batches;
        source=current;initialized=true;
        if(roots.empty())return {};
        const auto result=ResidentCompute::download(buffers[2],2*cells*sizeof(Real),aligned(output_count*sizeof(Real)));++stats.gpu_readbacks;
        std::vector<Real> out(output_count);std::memcpy(out.data(),result.data(),out.size()*sizeof(Real));return out;
    }
};
}
